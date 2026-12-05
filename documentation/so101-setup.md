# SO-101 setup

Reference: [LeRobot SO-101 guide, Linux](https://huggingface.co/docs/lerobot/so101?example=Linux).

## Communication issue: arm not found

When Physical AI Studio cannot talk to the arm, the motor IDs are not set:

1. Power everything off
2. Unplug all motor cables on the leader and the follower arm
3. Connect only the shoulder pan motor (the lowest one) to the controller
   board
4. Set the ID of each motor in Physical AI Studio, one motor at a time

After that, Physical AI Studio identifies the arm.

## Next steps

1. Calibrate both arms, leader and follower
2. Train the policies and the Anomalib detector in parallel

## End of day

Power everything off before leaving the station.
