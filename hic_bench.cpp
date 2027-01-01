// hic_bench: what does vkCopyMemoryToImage cost, and what does it do to the other cores?
//
//   Part 1  The cost of a call. The same 512 KiB go into an optimal tiling image in calls of 4 KiB to 512 KiB, from one thread.
//   Part 2  The neighbours. 1 to 8 threads copy, while another core only reads normal memory (L3 hits, or RAM). Printed: how much slower these reads get.
//
// Needs: x86-64 Linux, a Vulkan 1.3 device with VK_EXT_host_image_copy and resizable BAR (image memory that the CPU can write). No window, no shaders.
// Build: g++ -O2 -std=c++20 hic_bench.cpp -o hic_bench -lvulkan -lpthread
// Run:   ./hic_bench [--device N] [--part 1|2] [--seconds S] [--csv FILE]        (about 2 minutes, leave the PC alone meanwhile)
#include <vulkan/vulkan.h>

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#define CHECK(call)                                                                                                                                  \
	do {                                                                                                                                             \
		VkResult r_ = (call);                                                                                                                        \
		if (r_ < 0) {                                                                                                                                \
			fprintf(stderr, "%s: VkResult %d\n", #call, r_);                                                                                         \
			exit(1);                                                                                                                                 \
		}                                                                                                                                            \
	} while (0)

constexpr uint32_t KIB = 1024, WIDTH = 4096, PITCH = 16 * KIB,
                   ROWS = 1024; // the image: 4096 texels wide, a row of texels or blocks has 16 KiB in both formats, 1024 rows are 16 MiB
constexpr uint32_t BAND = 512 * KIB, BAND_ROWS = BAND / PITCH, BANDS = ROWS / BAND_ROWS; // one copy: 512 KiB, 32 rows
constexpr uint32_t MIN_ROWS = 8, BANDS_PER_THREAD = 4;

struct Format {
	const char* name;
	VkFormat format;
	uint32_t block, blockBytes;
};
constexpr Format BC3{ "BC3", VK_FORMAT_BC3_UNORM_BLOCK, 4, 16 }, RGBA8{ "RGBA8", VK_FORMAT_R8G8B8A8_UNORM, 1, 4 };

using Clock = std::chrono::steady_clock;
static double Seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static double Median(std::vector<double> v) {
	if (v.empty()) return 0;
	std::sort(v.begin(), v.end());
	return v[v.size() / 2];
}

// ------------------------------------------------------------------------------------------------------------------ the CPU

struct Cpu {
	int id, core, l3;
	long frequency;
}; // core and l3: the lowest CPU number that shares it

static std::string ReadLine(const std::string& path) {
	std::ifstream f(path);
	std::string s;
	std::getline(f, s);
	return s;
}

static std::vector<int> ParseList(const std::string& s) { // "0-3,8" -> 0 1 2 3 8
	std::vector<int> out;
	for (size_t i = 0; i < s.size();) {
		size_t end = s.find(',', i);
		if (end == std::string::npos) end = s.size();
		int a = 0, b = 0;
		int n = sscanf(s.substr(i, end - i).c_str(), "%d-%d", &a, &b);
		if (n < 1) break;
		for (int c = a; c <= (n == 2 ? b : a); c++) out.push_back(c);
		i = end + 1;
	}
	return out;
}

static std::vector<Cpu> ReadCpus() { // without the small cores of Intel's hybrid CPUs: they hold few writes at once and behave differently
	std::vector<Cpu> out;
	const std::string base = "/sys/devices/system/cpu/cpu";
	auto small = ParseList(ReadLine("/sys/devices/cpu_atom/cpus"));
	for (int c : ParseList(ReadLine("/sys/devices/system/cpu/online"))) {
		if (std::count(small.begin(), small.end(), c)) continue;
		const std::string p = base + std::to_string(c);
		auto core = ParseList(ReadLine(p + "/topology/thread_siblings_list")), l3 = ParseList(ReadLine(p + "/cache/index3/shared_cpu_list"));
		out.push_back({ c, core.empty() ? c : core[0], l3.empty() ? 0 : l3[0], atol(ReadLine(p + "/cpufreq/cpuinfo_max_freq").c_str()) });
	}
	return out;
}

static void Pin(int cpu) {
	cpu_set_t s;
	CPU_ZERO(&s);
	CPU_SET(cpu, &s);
	pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

static std::string CpuName() {
	std::ifstream f("/proc/cpuinfo");
	for (std::string l; std::getline(f, l);)
		if (l.rfind("model name", 0) == 0) return l.substr(l.find(':') + 2);
	return "unknown";
}

// ------------------------------------------------------------------------------------------------------------------ Vulkan

static VkInstance g_Instance;
static VkPhysicalDevice g_Gpu;
static VkDevice g_Device;
static VkQueue g_Queue;
static uint32_t g_Family = 0;
static VkPhysicalDeviceMemoryProperties g_Memory;
static VkImageLayout g_Layout = VK_IMAGE_LAYOUT_GENERAL;
static std::string g_Pci;
static PFN_vkCopyMemoryToImageEXT g_CopyMemoryToImage;
static PFN_vkCopyImageToMemoryEXT g_CopyImageToMemory;
static PFN_vkTransitionImageLayoutEXT g_TransitionImageLayout;

static bool Has(VkPhysicalDevice gpu, const char* extension) {
	uint32_t n = 0;
	vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr);
	std::vector<VkExtensionProperties> e(n);
	vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, e.data());
	return std::any_of(e.begin(), e.end(), [&](const auto& x) { return !strcmp(x.extensionName, extension); });
}

static void InitVulkan(int wanted) {
	VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
	app.apiVersion = VK_API_VERSION_1_3;
	VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	ici.pApplicationInfo = &app;
	CHECK(vkCreateInstance(&ici, nullptr, &g_Instance));
	uint32_t n = 0;
	vkEnumeratePhysicalDevices(g_Instance, &n, nullptr);
	std::vector<VkPhysicalDevice> gpus(n);
	vkEnumeratePhysicalDevices(g_Instance, &n, gpus.data());
	for (int pass = 0; pass < 2 && !g_Gpu; pass++)
		for (uint32_t i = 0; i < n && !g_Gpu; i++) { // the wanted one, otherwise a discrete card, otherwise any that has the extension
			VkPhysicalDeviceProperties p;
			vkGetPhysicalDeviceProperties(gpus[i], &p);
			if (Has(gpus[i], VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME) &&
			    (wanted >= 0 ? static_cast<int>(i) == wanted : pass == 1 || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU))
				g_Gpu = gpus[i];
		}
	if (!g_Gpu) {
		fprintf(stderr, "No device with VK_EXT_host_image_copy.\n");
		exit(1);
	}

	const bool pci = Has(g_Gpu, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
	VkPhysicalDevicePCIBusInfoPropertiesEXT bus{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT };
	VkPhysicalDeviceHostImageCopyPropertiesEXT host{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT };
	if (pci) host.pNext = &bus;
	VkPhysicalDeviceDriverProperties driver{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &host };
	VkPhysicalDeviceProperties2 p{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver };
	vkGetPhysicalDeviceProperties2(g_Gpu, &p);
	std::vector<VkImageLayout> src(host.copySrcLayoutCount), dst(host.copyDstLayoutCount);
	host.pCopySrcLayouts = src.data();
	host.pCopyDstLayouts = dst.data();
	vkGetPhysicalDeviceProperties2(g_Gpu, &p);
	for (VkImageLayout l : { VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL })
		if (std::count(src.begin(), src.end(), l) && std::count(dst.begin(), dst.end(), l)) {
			g_Layout = l;
			break;
		}
	vkGetPhysicalDeviceMemoryProperties(g_Gpu, &g_Memory);
	if (pci) {
		char b[64];
		snprintf(b, sizeof(b), "/sys/bus/pci/devices/%04x:%02x:%02x.%x", bus.pciDomain, bus.pciBus, bus.pciDevice, bus.pciFunction);
		g_Pci = b;
	}
	printf("GPU:    %s\nDriver: %s %s\nCPU:    %s\n", p.properties.deviceName, driver.driverName, driver.driverInfo, CpuName().c_str());

	uint32_t families = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(g_Gpu, &families, nullptr);
	std::vector<VkQueueFamilyProperties> q(families);
	vkGetPhysicalDeviceQueueFamilyProperties(g_Gpu, &families, q.data());
	while (g_Family + 1 < families && !(q[g_Family].queueFlags & VK_QUEUE_GRAPHICS_BIT)) g_Family++;
	const float priority = 1;
	VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
	qci.queueFamilyIndex = g_Family;
	qci.queueCount = 1;
	qci.pQueuePriorities = &priority;
	VkPhysicalDeviceHostImageCopyFeaturesEXT feature{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT };
	feature.hostImageCopy = VK_TRUE;
	VkPhysicalDeviceFeatures2 f{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &feature };
	f.features.textureCompressionBC = VK_TRUE;
	const char* extension = VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME;
	VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f };
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	dci.enabledExtensionCount = 1;
	dci.ppEnabledExtensionNames = &extension;
	CHECK(vkCreateDevice(g_Gpu, &dci, nullptr, &g_Device));
	vkGetDeviceQueue(g_Device, g_Family, 0, &g_Queue);
	g_CopyMemoryToImage = reinterpret_cast<PFN_vkCopyMemoryToImageEXT>(vkGetDeviceProcAddr(g_Device, "vkCopyMemoryToImageEXT"));
	g_CopyImageToMemory = reinterpret_cast<PFN_vkCopyImageToMemoryEXT>(vkGetDeviceProcAddr(g_Device, "vkCopyImageToMemoryEXT"));
	g_TransitionImageLayout = reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(vkGetDeviceProcAddr(g_Device, "vkTransitionImageLayoutEXT"));
}

static void PrintLink(const char* when) {
	if (!g_Pci.empty())
		printf("PCIe %s: %s, x%s\n", when, ReadLine(g_Pci + "/current_link_speed").c_str(), ReadLine(g_Pci + "/current_link_width").c_str());
}

static int MemoryType(uint32_t bits, VkMemoryPropertyFlags want) {
	for (uint32_t i = 0; i < g_Memory.memoryTypeCount; i++)
		if ((bits >> i & 1) && (g_Memory.memoryTypes[i].propertyFlags & want) == want) return static_cast<int>(i);
	return -1;
}

struct Image {
	VkImage image;
	VkDeviceMemory memory;
	std::byte* mapped;
}; // in the card's memory, mapped, so that a memcpy can go to the same place

static Image MakeImage(const Format& f) {
	VkImageCreateInfo ci{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ci.imageType = VK_IMAGE_TYPE_2D;
	ci.format = f.format;
	ci.extent = { WIDTH, ROWS * f.block, 1 };
	ci.mipLevels = ci.arrayLayers = 1;
	ci.samples = VK_SAMPLE_COUNT_1_BIT;
	ci.tiling = VK_IMAGE_TILING_OPTIMAL;
	ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
	Image i{};
	CHECK(vkCreateImage(g_Device, &ci, nullptr, &i.image));
	VkMemoryRequirements r;
	vkGetImageMemoryRequirements(g_Device, i.image, &r);
	const int type = MemoryType(r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
	if (type < 0) {
		fprintf(stderr, "No memory in the card that the CPU can write (resizable BAR off?).\n");
		exit(1);
	}
	VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
	ai.allocationSize = r.size;
	ai.memoryTypeIndex = static_cast<uint32_t>(type);
	CHECK(vkAllocateMemory(g_Device, &ai, nullptr, &i.memory));
	CHECK(vkBindImageMemory(g_Device, i.image, i.memory, 0));
	CHECK(vkMapMemory(g_Device, i.memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&i.mapped)));
	VkHostImageLayoutTransitionInfoEXT t{ VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO_EXT };
	t.image = i.image;
	t.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	t.newLayout = g_Layout;
	t.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	CHECK(g_TransitionImageLayout(g_Device, 1, &t));
	return i;
}

static void FreeImage(Image& i) {
	vkUnmapMemory(g_Device, i.memory);
	vkDestroyImage(g_Device, i.image, nullptr);
	vkFreeMemory(g_Device, i.memory, nullptr);
}

// An idle card lowers its clocks and the speed of its PCIe link. This keeps it busy with fills inside its own memory: nothing of it crosses the bus, and the thread sleeps nearly all the time.
struct KeepAwake {
	std::atomic<bool> stop{ false };
	std::thread thread;
	VkBuffer buffer{};
	VkDeviceMemory memory{};
	VkCommandPool pool{};
	VkFence fence{};
	KeepAwake() {
		VkBufferCreateInfo bi{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bi.size = 64u << 20;
		bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		CHECK(vkCreateBuffer(g_Device, &bi, nullptr, &buffer));
		VkMemoryRequirements r;
		vkGetBufferMemoryRequirements(g_Device, buffer, &r);
		VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
		ai.allocationSize = r.size;
		ai.memoryTypeIndex = static_cast<uint32_t>(MemoryType(r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
		CHECK(vkAllocateMemory(g_Device, &ai, nullptr, &memory));
		CHECK(vkBindBufferMemory(g_Device, buffer, memory, 0));
		VkCommandPoolCreateInfo pi{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
		pi.queueFamilyIndex = g_Family;
		CHECK(vkCreateCommandPool(g_Device, &pi, nullptr, &pool));
		VkFenceCreateInfo fi{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		CHECK(vkCreateFence(g_Device, &fi, nullptr, &fence));
		VkCommandBufferAllocateInfo ca{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		ca.commandPool = pool;
		ca.commandBufferCount = 1;
		VkCommandBuffer c;
		CHECK(vkAllocateCommandBuffers(g_Device, &ca, &c));
		VkCommandBufferBeginInfo cb{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		CHECK(vkBeginCommandBuffer(c, &cb));
		for (uint32_t i = 0; i < 64; i++) {
			vkCmdFillBuffer(c, buffer, 0, VK_WHOLE_SIZE, i);
			VkMemoryBarrier b{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT };
			vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
		}
		CHECK(vkEndCommandBuffer(c));
		thread = std::thread([this, c] {
			while (!stop) {
				VkSubmitInfo s{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
				s.commandBufferCount = 1;
				s.pCommandBuffers = &c;
				CHECK(vkQueueSubmit(g_Queue, 1, &s, fence));
				CHECK(vkWaitForFences(g_Device, 1, &fence, VK_TRUE, UINT64_MAX));
				CHECK(vkResetFences(g_Device, 1, &fence));
			}
		});
	}
	~KeepAwake() {
		stop = true;
		thread.join();
		vkDestroyFence(g_Device, fence, nullptr);
		vkDestroyCommandPool(g_Device, pool, nullptr);
		vkDestroyBuffer(g_Device, buffer, nullptr);
		vkFreeMemory(g_Device, memory, nullptr);
	}
};

// ------------------------------------------------------------------------------------------------------------------ one copy of 512 KiB

// One band of the image, cut into calls. Everything is prepared before the clock runs: the time of a copy is only the calls, and the fences between them.
struct Copy {
	std::vector<VkMemoryToImageCopyEXT> regions;
	std::vector<VkCopyMemoryToImageInfoEXT> calls;
	bool fence = false;

	// callBytes: how much one call copies. Up to 128 KiB a call is 8 rows high, larger ones are whole rows.
	// oneCall: the pieces become regions of one single call.
	Copy(const Format& f, VkImage image, const std::byte* source, uint32_t band, uint32_t callBytes, bool oneCall, bool fence_) : fence(fence_) {
		const uint32_t high = callBytes <= MIN_ROWS * PITCH ? MIN_ROWS : callBytes / PITCH, wide = callBytes / high;
		std::vector<size_t> first;
		auto add = [&](uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
			VkMemoryToImageCopyEXT r{ VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT };
			r.pHostPointer = source + y * PITCH + x;
			r.memoryRowLength = WIDTH;
			r.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			r.imageOffset = { static_cast<int32_t>(x / f.blockBytes * f.block), static_cast<int32_t>((band * BAND_ROWS + y) * f.block), 0 };
			r.imageExtent = { w / f.blockBytes * f.block, h * f.block, 1 };
			regions.push_back(r);
		};
		for (uint32_t y = 0; y < BAND_ROWS; y += high)
			for (uint32_t x = 0; x < PITCH; x += wide) {
				const uint32_t w = std::min(wide, PITCH - x), h = std::min(high, BAND_ROWS - y);
				if (!oneCall || first.empty()) first.push_back(regions.size());
				add(x, y, w, h);
			}
		first.push_back(regions.size());
		for (size_t i = 0; i + 1 < first.size(); i++) {
			VkCopyMemoryToImageInfoEXT c{ VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT };
			c.dstImage = image;
			c.dstImageLayout = g_Layout;
			c.regionCount = static_cast<uint32_t>(first[i + 1] - first[i]);
			c.pRegions = regions.data() + first[i];
			calls.push_back(c);
		}
	}
	void Run() const {
		for (const auto& c : calls) {
			CHECK(g_CopyMemoryToImage(g_Device, &c));
			if (fence) _mm_sfence();
		}
		_mm_sfence();
	}
};

static void CopyBytes(std::byte* to, const std::byte* from, uint32_t piece) {
	for (uint32_t o = 0; o < BAND; o += piece) {
		memcpy(to + o, from + o, std::min(piece, BAND - o));
		_mm_sfence();
	}
}

static bool Same(const Format& f, VkImage image, uint32_t band, const std::vector<std::byte>& source) { // reads a band back
	std::vector<std::byte> out(BAND);
	VkImageToMemoryCopyEXT r{ VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT };
	r.pHostPointer = out.data();
	r.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	r.imageOffset = { 0, static_cast<int32_t>(band * BAND_ROWS * f.block), 0 };
	r.imageExtent = { WIDTH, BAND_ROWS * f.block, 1 };
	VkCopyImageToMemoryInfoEXT c{ VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT };
	c.srcImage = image;
	c.srcImageLayout = g_Layout;
	c.regionCount = 1;
	c.pRegions = &r;
	CHECK(g_CopyImageToMemory(g_Device, &c));
	return out == source;
}

static std::vector<std::byte> RandomBytes(uint32_t seed) {
	std::vector<std::byte> v(BAND);
	std::mt19937 g(seed);
	for (auto& b : v) b = static_cast<std::byte>(g());
	return v;
}

// ------------------------------------------------------------------------------------------------------------------ part 1: the cost of a call

static FILE* g_Csv = nullptr;
template <typename... A> static void Csv(const char* format, A... a) {
	if (g_Csv) {
		fprintf(g_Csv, format, a...);
		fputc('\n', g_Csv);
	}
}

static void CostOfACall(int cpu, double seconds) {
	Pin(cpu);
	printf("\nPart 1: the cost of a call. One thread (CPU %d), medians\n", cpu);
	for (const Format& f : { BC3, RGBA8 }) {
		Image image = MakeImage(f);
		bool correct = true;

		// the smallest possible copy: one block. Its time is what a call costs before it has copied anything. With 64 such regions in one call: what a region costs
		std::vector<std::byte> source = RandomBytes(1);
		std::vector<VkMemoryToImageCopyEXT> blocks;
		for (uint32_t i = 0; i < 64; i++) {
			VkMemoryToImageCopyEXT r{ VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT };
			r.pHostPointer = source.data() + i * f.blockBytes;
			r.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			r.imageOffset = { static_cast<int32_t>(i * 64), 0, 0 };
			r.imageExtent = { f.block, f.block, 1 };
			blocks.push_back(r);
		}
		double cost[2];
		for (int way = 0; way < 2; way++) {
			VkCopyMemoryToImageInfoEXT c{ VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT };
			c.dstImage = image.image;
			c.dstImageLayout = g_Layout;
			c.regionCount = way ? 64 : 1;
			std::vector<double> t;
			const auto begin = Clock::now();
			while (Seconds(begin, Clock::now()) < seconds) {
				const auto a = Clock::now();
				for (uint32_t k = 0; k < 64; k++) {
					c.pRegions = way ? blocks.data() : &blocks[k];
					CHECK(g_CopyMemoryToImage(g_Device, &c));
					if (way) break;
				}
				t.push_back(Seconds(a, Clock::now()) / (way ? 1 : 64) * 1e9);
			}
			cost[way] = Median(t);
		}
		const double perRegion = (cost[1] - cost[0]) / 63;
		printf("\n%s, a call that copies one block: %.0f ns, every further region in the same call: %.0f ns\n", f.name, cost[0], perRegion);
		Csv("call,%s,one block,%.1f", f.name, cost[0]);
		Csv("call,%s,further region,%.1f", f.name, perRegion);

		enum { eCalls, eRegions, eFence, eMemcpy, eWays };
		const char* names[eWays] = { "many calls", "one call / many regions", "many calls + SFENCE", "memcpy + SFENCE" };
		printf("  512 KiB, us            ");
		for (const char* n : names) printf("%25s", n);
		printf("\n");
		for (uint32_t kib : { 4, 8, 16, 32, 64, 128, 256, 512 }) {
			std::vector<std::unique_ptr<Copy>> copies[eWays];
			std::vector<double> times[eWays];
			for (uint32_t b = 0; b < BANDS_PER_THREAD; b++) {
				copies[eCalls].push_back(std::make_unique<Copy>(f, image.image, source.data(), b, kib * KIB, false, false));
				copies[eRegions].push_back(std::make_unique<Copy>(f, image.image, source.data(), b, kib * KIB, true, false));
				copies[eFence].push_back(std::make_unique<Copy>(f, image.image, source.data(), b, kib * KIB, false, true));
			}
			for (int round = 0; round < 5; round++)
				for (int way = 0; way < eWays; way++) { // the ways take turns, so that a change of the clock hits all of them
					const auto begin = Clock::now();
					for (uint32_t i = 0; i < 4 || Seconds(begin, Clock::now()) < seconds / 5; i++) {
						const uint32_t b = i % BANDS_PER_THREAD;
						const auto a = Clock::now();
						if (way == eMemcpy)
							CopyBytes(image.mapped + b * BAND, source.data(), kib * KIB);
						else
							copies[way][b]->Run();
						if (const double t = Seconds(a, Clock::now()) * 1e6; i >= 2) times[way].push_back(t); // the first two warm up
					}
					if (round == 0 && way != eMemcpy) {
						const auto other = RandomBytes(100 + kib + way);
						std::copy(other.begin(), other.end(), source.begin());
						copies[way][0]->Run();
						correct &= Same(f, image.image, 0, source);
					} // new bytes at the same place, read back
				}
			printf("  calls of %3u KiB (%3u)  ", kib, BAND / KIB / kib);
			for (int way = 0; way < eWays; way++) {
				std::sort(times[way].begin(), times[way].end());
				const auto& t = times[way];
				printf("%25.1f", Median(t));
				Csv("size,%s,%s,%u,%u,%.2f,%.2f,%.2f", f.name, names[way], kib, BAND / KIB / kib, Median(t), t[t.size() / 10], t[t.size() * 9 / 10]);
			}
			printf("\n");
			fflush(stdout);
		}
		printf("  images read back: %s\n", correct ? "correct" : "WRONG");
		FreeImage(image);
	}
}

// ------------------------------------------------------------------------------------------------------------------ part 2: the neighbours

static void Keep(size_t v) { asm volatile("" : : "r"(v) : "memory"); } // the compiler has to believe that somebody needs the value

struct Chase { // dependent reads in random order, one per cache line: every read waits for the one before, so the time per read is the latency
	uint64_t* lines;
	size_t count, at = 0;
	explicit Chase(size_t bytes) : count(bytes / 64) {
		lines = static_cast<uint64_t*>(aligned_alloc(2u << 20, bytes));
		madvise(lines, bytes, MADV_HUGEPAGE);
		std::vector<uint32_t> order(count);
		std::iota(order.begin(), order.end(), 0u);
		std::shuffle(order.begin(), order.end(), std::mt19937(7));
		for (size_t i = 0; i < count; i++) lines[order[i] * 8ull] = order[(i + 1) % count] * 8ull;
	}
	~Chase() { free(lines); }
	double Run(double seconds) {
		size_t n = 0;
		const auto a = Clock::now();
		double t;
		do {
			for (int i = 0; i < 2048; i++) at = lines[at];
			Keep(at);
			n += 2048;
			t = Seconds(a, Clock::now());
		} while (t < seconds);
		return t / static_cast<double>(n) * 1e9;
	}
	void Warm() {
		for (size_t i = 0; i < count; i++) at = lines[at];
		Keep(at);
	}
};

struct Load {
	bool image;
	uint32_t kib;
	bool fence;
}; // what every copying thread does: 512 KiB as image copies or memcpy, in pieces of so many KiB, with or without a fence behind each

static void Neighbours(const std::vector<Cpu>& cpus, double seconds) {
	const Format& f = BC3;
	Image image = MakeImage(f);
	std::vector<Load> loads{ { true, 512, false } };
	for (uint32_t kib : { 1, 2, 4, 6, 8, 12, 16, 32 }) loads.push_back({ true, kib, true });
	loads.push_back({ false, 512, false });
	for (uint32_t kib : { 1, 2, 4, 8, 16 }) loads.push_back({ false, kib, true });

	// the victim on one of the fastest cores, never beside a copying thread on the same core
	std::vector<Cpu> order = cpus;
	std::stable_sort(order.begin(), order.end(), [](const Cpu& a, const Cpu& b) { return a.frequency > b.frequency; });
	const Cpu victim = order[0];
	for (bool same : { true, false }) {
		std::vector<int> threads;
		for (bool second : { false, true }) {
			std::set<int> used;
			for (const Cpu& c : order)
				if (c.core != victim.core && (c.l3 == victim.l3) == same && ((c.id != c.core) == second)) threads.push_back(c.id);
		} // first one thread per core, then the second ones
		if (threads.empty()) continue;
		threads.resize(std::min<size_t>(threads.size(), 8));
		printf("\nPart 2: the neighbours. One core (CPU %d) only reads normal memory, the others copy 512 KiB each, again and again%s\n  CPUs that "
		       "copy, in this order:",
		       victim.id, same ? ", all in the same L3" : ", in ANOTHER L3");
		for (int c : threads) printf(" %d", c);
		printf("\n");

		struct Worker {
			std::vector<std::byte> source;
			std::vector<std::vector<std::unique_ptr<Copy>>> copies;
			std::thread thread;
			alignas(64) std::atomic<uint64_t> bytes{ 0 };
		};
		std::atomic<int> load{ -1 };
		std::atomic<uint32_t> active{ 0 };
		std::atomic<bool> stop{ false };
		std::vector<std::unique_ptr<Worker>> workers;
		for (uint32_t w = 0; w < threads.size(); w++) {
			auto worker = std::make_unique<Worker>();
			worker->source = RandomBytes(w + 1);
			for (const Load& l : loads) {
				auto& c = worker->copies.emplace_back();
				if (l.image)
					for (uint32_t b = 0; b < BANDS_PER_THREAD; b++)
						c.push_back(
						    std::make_unique<Copy>(f, image.image, worker->source.data(), w * BANDS_PER_THREAD + b, l.kib * KIB, false, l.fence));
			}
			worker->thread = std::thread([&, w, self = worker.get()] {
				Pin(threads[w]);
				for (uint32_t i = 0; !stop; i++) {
					const int now = load;
					if (now < 0 || w >= active) { // asleep, not spinning: a busy second thread on the same core would slow the copies down
						load.wait(now);
						continue;
					}
					const uint32_t b = i % BANDS_PER_THREAD;
					const Load& l = loads[static_cast<size_t>(now)];
					if (l.image)
						self->copies[static_cast<size_t>(now)][b]->Run();
					else
						CopyBytes(image.mapped + (w * BANDS_PER_THREAD + b) * BAND, self->source.data(), l.kib * KIB);
					self->bytes += BAND;
				}
			});
			workers.push_back(std::move(worker));
		}
		Pin(victim.id);
		struct Row {
			std::vector<double> ns, speed;
		};
		for (const auto& [name, bytes] :
		     { std::pair<const char*, size_t>{ "reads that hit the L3 (4 MiB)", 4u << 20 }, { "reads from RAM (256 MiB)", 256u << 20 } }) {
			Chase chase(bytes);
			chase.Warm();
			std::vector<uint32_t> counts;
			for (uint32_t n : { 1, 2, 4, 8 })
				if (n <= threads.size()) counts.push_back(n);
			std::map<std::pair<size_t, uint32_t>, Row> rows;
			std::vector<double> quiet;
			for (int round = 0; round < 3; round++)
				for (uint32_t n : counts) {
					load = -1;
					load.notify_all();
					std::this_thread::sleep_for(std::chrono::milliseconds(3));
					quiet.push_back(chase.Run(seconds / 4));
					std::vector<size_t> turns(loads.size()); // the rows in a new random order every round
					std::iota(turns.begin(), turns.end(), size_t{ 0 });
					std::shuffle(turns.begin(), turns.end(), std::mt19937(static_cast<uint32_t>(round) * 16 + n));
					for (size_t l : turns) {
						load = -1;
						active = n;
						load = static_cast<int>(l);
						load.notify_all();
						std::this_thread::sleep_for(std::chrono::milliseconds(3));
						uint64_t before = 0, after = 0;
						for (auto& w : workers) before += w->bytes;
						const auto a = Clock::now();
						const double ns = chase.Run(seconds / 4);
						for (auto& w : workers) after += w->bytes;
						rows[{ l, n }].ns.push_back(ns);
						rows[{ l, n }].speed.push_back(static_cast<double>(after - before) / Seconds(a, Clock::now()) / 1e9);
					}
				}
			load = -1;
			load.notify_all();
			const double base = Median(quiet);
			printf("\n  %s: %.1f ns beside idle threads. Beside copies: times as long, and the speed of all copies together in GB/s\n  %-34s", name,
			       base, "");
			for (uint32_t n : counts) printf("%6u thread%s     ", n, n > 1 ? "s" : " ");
			printf("\n");
			for (size_t l = 0; l < loads.size(); l++) {
				char label[64];
				snprintf(label, sizeof(label), loads[l].fence ? "%s, %u KiB + SFENCE" : "%s, 512 KiB", loads[l].image ? "image copy" : "memcpy",
				         loads[l].kib);
				printf("  %-34s", label);
				for (uint32_t n : counts) {
					const Row& r = rows[{ l, n }];
					printf("%7.2fx %5.2f     ", Median(r.ns) / base, Median(r.speed));
					Csv("neighbour,%s,%s,%s,%u,%d,%u,%.2f,%.3f,%.3f", same ? "same L3" : "other L3", bytes > (64u << 20) ? "RAM" : "L3",
					    loads[l].image ? "image copy" : "memcpy", loads[l].kib, loads[l].fence, n, base, Median(r.ns) / base, Median(r.speed));
				}
				printf("\n");
				fflush(stdout);
			}
		}
		stop = true;
		load = -2;
		load.notify_all();
		for (auto& w : workers) w->thread.join();
	}
	FreeImage(image);
}

int main(int argc, char** argv) {
	int device = -1, part = 0;
	double seconds = 0.2;
	const char* csv = nullptr;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
		if (a == "--device" && v)
			device = atoi(argv[++i]);
		else if (a == "--part" && v)
			part = atoi(argv[++i]);
		else if (a == "--seconds" && v)
			seconds = atof(argv[++i]);
		else if (a == "--csv" && v)
			csv = argv[++i];
		else {
			printf("hic_bench [--device N] [--part 1|2] [--seconds S] [--csv FILE]\n  --seconds  measuring time per value, default 0.2\n");
			return a == "--help" ? 0 : 1;
		}
	}
	if (csv) g_Csv = fopen(csv, "w");
	InitVulkan(device);
	const std::vector<Cpu> cpus = ReadCpus();
	if (cpus.size() < 2) {
		fprintf(stderr, "Needs at least two cores.\n");
		return 1;
	}
	{
		KeepAwake awake;
		std::this_thread::sleep_for(std::chrono::milliseconds(500));
		PrintLink("at the start");
		int cpu = cpus[0].id;
		long best = 0;
		for (const Cpu& c : cpus)
			if (c.core != cpus[0].core && c.frequency > best) {
				best = c.frequency;
				cpu = c.id;
			} // a fast core, but not the first one, where interrupts land
		if (part != 2) CostOfACall(cpu, seconds);
		if (part != 1) Neighbours(cpus, seconds);
		PrintLink("at the end");
	}
	if (g_Csv) fclose(g_Csv);
	return 0;
}
