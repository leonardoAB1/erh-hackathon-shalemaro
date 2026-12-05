# KPI candidates

Candidates for the team's brainstorming session, not a selection. Each one
says what it measures, why it matters and how we measure it on the station.
The organisers asked for KPIs for the project and for Intel to work on; both
are here. Every number below can be computed from the monitoring logs
(`pixi run summary`, see [setup.md](setup.md#monitoring)) or from a short
dedicated test.

## Project KPIs

### Quality of the sort (task success, 25 points)

**Energy per sorted block** (J/block), a strong candidate.
- What: package energy from RAPL over a run, divided by blocks sorted
- Why: one number that combines speed and power on Core Ultra, the two
  things the efficiency criterion asks for. It rewards a faster cycle as much
  as a lighter model, and it reads as a product number (cost per part)
- How: monitor energy column over the run window, trial log for the count

**Escape rate** (%).
- What: defective blocks that end in the good bowl, over all defective blocks
- Why: the costly error in quality control; a defect that reaches the
  customer. Judges score accuracy; this is the half of accuracy that matters
  most to a factory
- How: trial log, truth against bowl

**Overkill rate** (%).
- What: good blocks rejected, over all good blocks
- Why: the other half of accuracy. A detector tuned only for escapes rejects
  too much; reporting both shows the threshold was chosen, not guessed
- How: trial log

**Cycle time** (s/block, p50 and p95).
- What: time from the start of a pick to the block resting in its bowl
- Why: named in the rubric. p95 shows the slow outliers a demo hides
- How: trial log start and end times

**Throughput** (blocks/min).
- What: blocks sorted per minute over a continuous run
- Why: includes the idle time between blocks that cycle time leaves out
- How: trial count over the run window

**First-attempt grasp rate** (%) and **recovery rate** (%).
- What: blocks picked on the first try; failed grasps that succeed on retry
- Why: grasp failures cost the most time; recovery shows the loop handles
  them without a person
- How: grasp attempts column in the trial log

**Robustness curve** (% success per layout).
- What: success rate on the nominal, shifted (offset and rotation),
  cluttered and changed-light layouts; also as a share of nominal
- Why: the rubric names robustness to shifted objects and clutter. A curve
  shows where the system breaks, which is more convincing than one number
- How: layout column in the trial log, same block set per layout

**Cell OEE** (%).
- What: availability x performance x quality, the standard KPI for an
  industrial work cell
- Why: frames the demo as a product a factory would buy; strong for the
  presentation criterion
- How: availability from uptime during the run, performance from cycle time
  against a target, quality from the escape and overkill rates

### Detection

**Image AUROC and F1 at the operating threshold**.
- What: detector quality independent of the arm
- Why: separates detection errors from manipulation errors when the sort
  fails
- How: held-out labelled crops, Anomalib metrics

**Data efficiency** (good images to reach the target recall).
- What: how many good examples the detector needs
- Why: a factory changes products; fewer images means faster retooling
- How: train on 10, 25, 50, 100 images, plot recall

**Unseen-defect recall** (%).
- What: recall on defect types absent from every training image
- Why: the point of anomaly detection; it should catch defects nobody
  listed
- How: hold back one defect type entirely

### Defect type

See [architecture.md](architecture.md#defect-type).

**Type accuracy** (% on known types).
- What: share of defective blocks whose type is named correctly
- Why: the type drives sorting by rule and the defect Pareto; a wrong type
  sends a block to the wrong bowl or misleads production
- How: `true_type` against `predicted_type` in the trial log;
  `pixi run summary` prints it with the count per type

**Unknown-type rejection** (%).
- What: share of blocks with a defect type never seen in training that are
  marked `unknown` instead of a wrong known type
- Why: a factory meets new defects; the cell must flag them, not mislabel
  them
- How: hold back one defect type from the examples

**Type latency** (ms per block).
- What: time the type step adds after detection, per device
- Why: shows the extra insight costs little cycle time when it runs on the
  NPU
- How: step timer around the type step

### Intel tech integration (25 points)

**Device placement map**.
- What: which model runs on NPU, GPU and CPU, and why
- Why: the rubric scores offloading; a clear map with reasons is the
  evidence
- How: step timer device column

**Speedup against CPU FP32** (x, per model).
- What: latency on the chosen device and precision against the CPU FP32
  baseline
- Why: shows what OpenVINO and the accelerators bought
- How: step timer, one run per configuration

**Accuracy change after export** (percentage points, per precision).
- What: task or detection accuracy after OpenVINO FP16 and INT8 export
  against PyTorch
- Why: speed without accuracy loss is the claim judges will question
- How: same test set before and after export

### System efficiency (25 points)

**Latency per inference step** (ms, p50, p95, jitter, per device).
- Why: named in the rubric; jitter matters for smooth arm motion
- How: step timer

**Control rate achieved** (Hz against the policy's rate).
- What: actions per second sent to the arm against what the policy expects
- Why: a policy starved of actions moves jerkily and fails grasps
- How: step timer count per second during a run

**Average and peak package power** (W).
- Why: named in the rubric
- How: monitor power column

**Thermal headroom** (degrees C below throttling) and **throttling** (yes or
no).
- What: peak package temperature during a 10 minute continuous run, and
  whether clocks dropped
- Why: named in the rubric; a demo that throttles after 5 minutes is not a
  product
- How: monitor temperature and frequency columns

**CPU headroom for control** (% idle while models run).
- Why: shows offloading left the CPU free for the robot loop
- How: monitor CPU load column

### Creativity and presentation (25 points)

**Retooling time** (minutes from a new defect type to a deployed detector).
- Why: the business case for anomaly detection over a trained classifier
- How: stopwatch from the first new image to the detector running in the
  loop

**Demonstrations per policy** (episodes for the target success rate).
- Why: data cost of teaching the arm a new task
- How: train on growing subsets of the recorded episodes

**Training cost per policy** (USD and minutes on Modal).
- Why: the real cost of the cloud part of the pipeline
- How: Modal job history

## KPIs proposed for Intel

Platform KPIs for Intel to track and improve, each with our measured value
from the station as the first data point.

**Policy switch latency** (ms).
- What: time to swap between policies (pick, sort good, sort bad),
  including model load and NPU compile on first use
- Why: a cell that changes task per part switches models constantly; first
  inference latency decides whether that is practical on the NPU
- How: step timer around load and first inference

**NPU export coverage** (%).
- What: share of Studio policies (ACT, SmolVLA, Pi0.5) and Anomalib models
  that compile and run fully on the NPU without falling back to the CPU
- Why: offloading is only possible for what compiles
- How: try each export, record the result

**Export accuracy parity** (percentage points).
- What: success after OpenVINO export against PyTorch, per precision
- Why: tells users whether INT8 is safe for robot policies
- How: same test set before and after

**Concurrent inference cost** (% slowdown).
- What: latency of the anomaly model and the policy running together on NPU
  and GPU, against each running alone
- Why: real cells run several models at once; contention is invisible in
  single-model benchmarks
- How: step timer, models alone and together

**End-to-end latency breakdown** (% of loop time).
- What: share of camera capture, pre-processing, detection, policy and the
  serial command in one loop
- Why: shows where the stack, not the model, costs time
- How: step timer around each stage

**Energy per inference per device** (mJ).
- Why: the number that makes NPU offload a measurable win
- How: monitor energy during a fixed number of inferences per device

**Local training time** (minutes for ACT on the iGPU).
- What: training a usable ACT policy on the laptop's Intel GPU, no cloud
- Why: removes the cloud dependency for small policies; today VLA training
  needs NVIDIA GPUs
- How: one training run on XPU against the same run on Modal

**Time to first motion** (minutes and manual steps).
- What: from a fresh station to the first policy moving the arm, with the
  number of manual steps and setup errors on the way
- Why: developer experience decides adoption; our setup log is the data
- How: our setup notes and scripts, timed

## Test protocol

- A fixed block set, for example 10 good and 10 defective, the same in every
  run
- Four layouts: nominal, shifted (offset and rotation), cluttered, changed
  light
- Each block logged with `log_trial`: layout, truth, verdict, bowl, grasp
  attempts, start and end time
- Monitor running for the whole session; note each run's start and end time
  for `pixi run summary`
- 10 minute continuous run for thermal headroom

## Results

Filled for the KPIs the team picks.

| KPI | Value | Run | Notes |
|-----|-------|-----|-------|
| | | | |
