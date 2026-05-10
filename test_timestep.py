import zarr

root = zarr.open("data/demo_test/replay_buffer.zarr", mode='r')

print(list(root['data'].keys()))