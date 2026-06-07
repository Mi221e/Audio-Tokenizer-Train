import numpy as np
path = "/home/chenmingzhen/Arc_Audio_Tokenizer/descript-audio-codec/scripts/test_recon.wav.npy"
arr = np.load(path, allow_pickle=True)
print(arr.shape, arr.dtype)
print(arr) 