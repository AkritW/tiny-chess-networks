"""Test-session setup shared by every test file."""

from tensorboard.summary.writer import event_file_writer

# TensorBoard names event files `events.out.tfevents.<second>.<host>.<pid>.<uid>`, where
# the uid counts writers in this process, and reads a folder's files in name order. Two
# writers inside one test process and one second can get uids 9 and 10, and "10" sorts
# before "9", causing the purge to drop scalars. Separate runs never share a pid, so only
# tests meet this. Starting the counter at a million gives every uid the same digit count.
event_file_writer._global_uid = event_file_writer.AtomicCounter(1_000_000)
