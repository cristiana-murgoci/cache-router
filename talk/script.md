# Talk script, about 10 minutes

Built from the text on the slides. Read it aloud once and change any sentence
that doesn't sound like you. Target pace: a little slower than conversation.

---

**Slide 1 · Title** (0:20)

Hi, I'm Cristiana. My project is about making new LLM replicas start faster.
It started as a project on cache-aware routing, and the experiments pushed me
toward cold start.

**Slide 2 · Outline** (0:40)

I'll go through four parts: the problem, what I learned from routing, where a
replica's startup time actually goes, and the limits of what I've shown so far.

If you remember one thing, it's this: copying 74 megabytes of compile caches to
a new machine cut a replica's start from 255 seconds to 61. That's within 8
seconds of restarting a replica that's already warm.

**Slide 3 · The problem** (1:00)

When traffic rises, an autoscaler adds replicas. But until a new replica can
answer, every request queues on the replicas that are already running.

Traffic can spike in seconds, and a new replica takes minutes. So the operator
pays either way: either you keep idle GPUs warm as a reserve, which costs money,
or your users get slow answers during the spike.

On my testbed, the very first start of a replica on a new machine took 402
seconds. Restarting on the same machine took 53. Most of that gap turns out to
be one-time work that could be done once and reused.

**Slide 4 · Testbed** (1:00)

First, the testbed. I ran two GPUs on AWS, each an NVIDIA L40S, with vLLM
serving Qwen 3.5 9B, one replica per GPU. In front of them is llm-d, the
open-source router, running without Kubernetes.

I sent 240 requests of about three thousand tokens each, with half of each
prompt shared. All 240 were served with no errors, and the median time to first
token was 0.21 seconds. About 29 percent of prompt tokens came from cache. The
ceiling here is about 38 percent, because this model caches in blocks of 576
tokens.

To be clear, this shows the testbed works end to end. It doesn't yet show that
cache-aware routing beats simpler routing on real GPUs. That comparison is
still to run.

**Slide 5 · Routing** (1:15)

My original project was a cache-aware router, so I compared policies in
LLMServingSim on a real trace from Mooncake.

The table shows the main result: every policy gets between 69 and 74 percent
cache hits. My policy with alpha equal to one has the best hit rate but the
worst tail latency, because it sends too much work to the replica that holds
the cache. llm-d's weights had the best tail.

The figure on the right, from my own simulator, shows something more significant: going
from 8 to 16 replicas cuts the p99 latency in half, while changing the routing
policy moves it by about ten percent. So how many replicas you have matters
far more than which replica you pick.

That's why I turned to the question of how fast you can add a replica.

**Slide 6 · Where the 402 seconds go** (1:15)

So where do the 402 seconds of a first start go? Three parts. Compiling GPU
code, from Triton and FlashInfer, takes 177 seconds. Downloading the model
takes 153. Everything else is 73.

That was the surprise for me. I expected the download to dominate. Instead,
compiling costs more than the download, and the result of all that compiling is
only 74 megabytes on disk. Every new machine throws it away and rebuilds it
from scratch.

**Slide 7 · The papers' targets** (1:15)

Before building anything, I checked two recent cold-start papers against
the current version, vLLM 0.34.

Medusa saves startup state, like the KV-cache sizing and the CUDA graphs, and
reuses it. vLLM 0.34 already ships a saved startup plan based on the same idea.
When I turned it on, it saved under one second, because the profile run still
compiles the model anyway. CUDA graph capture, Medusa's other target, takes
seven seconds.

On a warm start, the GPU actually sits idle for the first 25 seconds while
Python imports libraries and builds the config. HydraServe targets fetching and
loading the model, which I haven't attacked yet.

**Slide 8 · The result** (2:00, slow down)

So here is the main result. Every bar is a new replica starting, with the model
already on disk.

The top bar is the baseline: stock vLLM with no caches. It's what every fresh
machine pays: 255 seconds.

Next, I copied the compile caches from another machine. That only got to 142
seconds, and I wanted to know why. Triton reused its cache, but FlashInfer
rebuilt its module, which took 83 seconds.

The reason is its build tool, ninja. Ninja rebuilds whenever a source file
looks newer than the build. The second machine had installed the package 38
minutes after the first machine built the cache, so from ninja's point of view,
a perfectly good cache looked out of date.

When I set those source files to an earlier date, the start dropped to 61
seconds. That's within 8 seconds of restarting a replica that's already warm,
which is the grey bar at the bottom.

*(pause)*

**Slide 9 · What it buys an autoscaler** (1:00)

Why does a faster start matter? I built an autoscaler on top of llm-d's routing
in simulation, calibrated with the numbers from my real GPU run, and replayed a
two-hour day of traffic.

To keep 99 percent of requests under one second, a fixed fleet needs 10
replicas, which is 20 GPU-hours. With the 402-second start of a new machine,
autoscaling saves nothing: no threshold setting even reached 99 percent. With
the 61-second start from shipped caches, the autoscaler needed 13.8 GPU-hours.
That's 31 percent less than the fixed fleet, and 14 percent less than with
stock vLLM's 255-second start. This is a simulation, so it's a first estimate.

**Slide 10 · Limits and next steps** (1:00)

There are real limits. The cache copy is one run per condition; only the warm
start was repeated, four times. Both machines had the same GPU, image and
package versions, so other GPUs and versions are untested. The second machine
already had the model on disk, so 61 seconds leaves out the 153-second
download. And the date fix is done by hand, with correctness checked by one
request per start.

Next, I want to make copying the caches and fixing the dates a step every new
replica runs automatically, attack the model download, and build the autoscaler
on top of llm-d, with a baseline router on the GPUs.

Thank you. I'm happy to take questions.
