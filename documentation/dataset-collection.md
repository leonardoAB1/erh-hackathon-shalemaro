# Dataset collection process
From [the architecture doc](architecture.md), we broadly have three tasks:
- pick for inspection
- sort bad
- sort good

## Pick for inspection
To add variation to the picking for inspection, change following conditions:
- Add clutter
- Change blocks orientation
- Add occlusion
- Drop the blocks
- Change lighting conditions

### Dataset 1
50 episodes
Task: pick block, present it to camera

Variations:
- Change blocks orientation
- Drop the blocks

## Sort bad/good
Training set: 

To add variation to the validation set, we use markers to add "defects" that a 
baseline anomaly detector should tag. 

### Dataset 2
8 episodes, each for each block type
Task: With the block already held, show it to the camera
Purpose: Memory bank for the PatchCore anomaly detector

Variations:
-