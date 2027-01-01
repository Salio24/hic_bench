# hic_bench

Two questions about `vkCopyMemoryToImage` (`VK_EXT_host_image_copy`, Vulkan 1.4) into an optimal tiling image in the graphics card's memory:

1. **What does a call cost?** The same 512 KiB, split into calls of 4 KiB to 512 KiB.
2. **What does it do to the other cores?** While 1 to 8 threads copy, another core only reads normal memory. How much slower do its reads get?

One C++ file, Vulkan only. No window, no shaders, no GPU work apart from fills that keep the card awake.

## Build and run

Linux, x86-64, resizable BAR on, a driver with `VK_EXT_host_image_copy`:

```
g++ -O2 -std=c++20 hic_bench.cpp -o hic_bench -lvulkan -lpthread
./hic_bench --csv result.csv
```

It takes about a minute. Leave the PC alone meanwhile: part 2 measures what other threads feel, so every other program shows up in it.

| option | |
|---|---|
| `--device N` | the N-th Vulkan device. Default: the first discrete card that has the extension |
| `--part 1`, `--part 2` | only one of the two parts |
| `--seconds S` | measuring time per value, default 0.2 |

## What is measured

**Part 1, one thread.** An image of 16 MiB, BC3 and RGBA8, mapped in the card's memory. All structures are filled before the clock starts, so the times are the calls and nothing else. The ways take turns (five rounds), values are medians. The source lies in the cache.

- *A call that copies one block*: what a call costs before it has copied anything worth mentioning. *Every further region*: the same for a region of a call.
- *many calls*: 512 KiB in calls of the given size. *One call / many regions*: the same pieces as regions of one call. *+ SFENCE*: a fence behind every call.
- *memcpy + SFENCE*: plain copies of the same size into the same memory. This is what the bus and the CPU can do.
- At the end new bytes are copied in every way and read back.

**Part 2, the neighbours.** One core follows a random chain of cache lines: 4 MiB (too large for the L2, hits the L3) or 256 MiB (RAM). Every read waits for the one before, so the time per read is the latency. The threads beside it copy 512 KiB each, again and again, as image copies or with `memcpy`, in pieces of the given size with an `SFENCE` behind each.

- The table says how many times as long a read takes as beside idle threads, and how fast all copies together are.
- The copying threads are pinned to cores that share the victim's L3, one per core first. Threads that have nothing to do sleep: a busy second thread on the same core would slow the copies down and hide the effect. The rows run in a new random order every round, three rounds, values are medians. On CPUs with several L3 caches the test runs a second time with copiers from another L3.
- The small cores of Intel's hybrid CPUs are left out.

## Why it matters

Writes into the card's memory leave the CPU through queues in the L3. If the cores write faster than the bus takes, these queues fill up, and every other core that needs the L3 waits behind them, although it never touches the bus. What counts is how much is on its way at once, over all threads. A fence behind every few KiB keeps that small, and the copies stay as fast.

That only works if a call is cheap. Where every call has a high fixed price, small calls cost more than they save, and the fence would have to be inside the driver's own loop.

## Reading the numbers

- Look at the two lines about the PCIe link. An idle card lowers its link, and then every number is different.
- On a narrow bus part 1 hides the price of a call: the copy waits for the bus anyway. The line with one block shows it all the same.
- CPUs differ. Compare drivers only together with the CPU's name.
