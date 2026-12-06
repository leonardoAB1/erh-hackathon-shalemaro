"""Classical pick and place: depth brick detection, taught pick map, motion.

No learned policy and no camera calibration. The overhead RealSense finds
bricks as blobs above the table plane, a map taught by hand-guiding the arm
turns a brick's pixel and angle into joint targets, and a state machine
runs detect, approach, grasp, verify, place.
"""
