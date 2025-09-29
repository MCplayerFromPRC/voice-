import os
import pickle
import numpy as np
import sys
sys.path.append("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/modeling")
from train_processor import AsteroidTrainProcessor
from tqdm import tqdm

folder = "/inspire/hdd/project/embodied-multimodality/public/TTSBackbone/data_path/omni/dialect/shanghai"
files = [os.path.join(folder, each) for each in os.listdir(folder) if each.endswith(".pkl")]
processor = AsteroidTrainProcessor.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/btjiang/OmniArch1/HFCKPT/processor")
prefix = np.array([151644, 872, 198, 27, 2153, 5294, 15996, 397, 2610, 525, 458, 15235, 17847, 11, 22333, 553, 12562, 72, 21392, 624, 2610, 525, 458, 77123, 8806, 38875, 4712, 481, 4486, 6923, 264, 3175, 53868, 7699, 12327, 429, 25470, 11017, 1196, 594, 3239, 624, 7771, 1887, 5795, 374, 311, 1795, 279, 13872, 594, 11221, 518, 1817, 1943, 11, 3371, 9253, 553, 279, 366, 872, 17740, 29, 4772, 624, 522, 2153, 5294, 15996, 1339, 27, 2566, 84881, 397, 2, 52289, 14562, 198, 32, 2710, 311, 2524, 279, 3037, 315, 3381, 1882, 624, 12, 1565, 1866, 44622, 81917, 697, 3119, 304, 1565, 151667, 151668, 63, 9492, 1573, 23163, 624, 12, 1565, 3849, 44622, 19813, 279, 7699, 3118, 389, 279, 11221, 2041, 894, 92466, 1467, 382, 2, 29073, 4504, 198, 2082, 7546, 18860, 279, 1372, 315, 4911, 21326, 311, 387, 7907, 624, 12, 1416, 279, 1760, 374, 7046, 1091, 220, 16, 11, 9793, 264, 12460, 7743, 311, 1817, 18601, 4772, 320, 68, 1302, 2572, 77644, 50, 16, 60, 7808, 77644, 50, 17, 60, 32881, 3118, 389, 279, 1565, 51167, 59501, 62338, 2, 21045, 198, 14551, 279, 2790, 3084, 315, 279, 1590, 7907, 7699, 12327, 624, 12, 1565, 3902, 44622, 5443, 264, 5810, 12094, 17857, 3118, 389, 279, 1565, 1178, 59501, 63, 323, 1565, 51167, 59501, 18639, 12, 77644, 4082, 60, 44622, 27196, 279, 8806, 4379, 311, 5978, 279, 1590, 7699, 594, 8090, 25470, 9071, 419, 897, 382, 2, 20265, 198, 14551, 279, 8123, 2188, 315, 279, 1590, 7907, 7699, 624, 12, 1565, 3902, 44622, 5443, 264, 5810, 8123, 2188, 3118, 389, 279, 1565, 1178, 59501, 63, 323, 1565, 51167, 59501, 18639, 12, 77644, 957, 60, 44622, 2573, 279, 2550, 8123, 311, 429, 5189, 2188, 382, 2, 17927, 198, 14551, 279, 7699, 82504, 315, 279, 1590, 7907, 2550, 624, 12, 1565, 3902, 44622, 5443, 5810, 82504, 3118, 389, 279, 1565, 1178, 59501, 63, 323, 1565, 51167, 59501, 18639, 12, 77644, 957, 60, 44622, 19813, 1667, 429, 5189, 4271, 382, 2, 14594, 3665, 198, 32, 2710, 311, 2524, 279, 8692, 315, 22864, 5112, 1538, 9492, 624, 12, 1565, 1866, 44622, 13848, 279, 5112, 1538, 9492, 2878, 279, 1565, 1178, 59501, 18639, 220, 481, 77644, 3087, 60, 63, 320, 68, 1302, 2572, 77644, 4260, 7443, 60, 7808, 77644, 66, 1384, 60, 63, 1648, 362, 4445, 658, 1538, 11, 5656, 279, 12159, 5112, 2456, 476, 19772, 518, 419, 1459, 624, 220, 481, 30586, 3087, 1472, 3087, 43626, 320, 68, 1302, 2572, 30586, 79, 517, 287, 29, 1112, 1318, 26418, 79, 517, 287, 43626, 1648, 362, 28659, 1538, 11, 678, 43810, 1467, 1969, 387, 12600, 304, 279, 1584, 7481, 553, 279, 1538, 320, 68, 1302, 2572, 1393, 25279, 287, 4292, 12, 1565, 3849, 44622, 38971, 678, 5112, 1538, 9492, 382, 2, 92179, 14594, 198, 73816, 279, 4004, 7699, 4573, 624, 12, 1565, 6697, 44622, 19813, 4240, 7743, 7699, 1172, 624, 12, 77644, 4684, 60, 44622, 362, 52844, 1467, 914, 320, 68, 1302, 2572, 1565, 64, 11340, 10799, 8061, 448, 28727, 69357, 7808, 1565, 29093, 15679, 389, 264, 3241, 63, 701, 279, 21355, 7743, 1265, 387, 7907, 448, 264, 4004, 34188, 3754, 429, 9071, 419, 4008, 382, 2, 2918, 59501, 198, 785, 6200, 1467, 2213, 429, 3880, 311, 387, 16099, 1119, 8806, 13, 715, 12, 1096, 1467, 1231, 6644, 18601, 9492, 77644, 21999, 60, 63, 323, 5112, 1538, 9492, 382, 2, 27930, 59501, 198, 32, 1140, 429, 18653, 279, 7743, 17452, 369, 1817, 18601, 13, 715, 785, 1372, 315, 3589, 1969, 6144, 1565, 82036, 4504, 28587, 8886, 1509, 374, 23126, 438, 77644, 21999, 5669, 897, 7808, 1380, 1565, 957, 63, 646, 387, 825, 315, 2326, 4494, 624, 12, 1565, 3902, 44622, 22201, 264, 14452, 7743, 3118, 389, 279, 1467, 594, 2266, 624, 12, 77644, 1318, 4008, 60, 44622, 4230, 264, 7743, 12579, 279, 4008, 624, 12, 77644, 16291, 7699, 60, 44622, 27913, 279, 7743, 504, 279, 3897, 7699, 2530, 624, 522, 2566, 84881, 1339, 27, 872, 17740, 397, 12, 52289])
lprefix = np.full((prefix.shape[0], 9), -100)
lprefix[..., 0] = prefix


def process_one_item(item):
    input_ids = item.pop("input_ids")
    labels = item.pop("labels")
    new_input_ids = np.concatenate([prefix, input_ids[128:]])
    new_attention_mask = np.ones(new_input_ids.shape, dtype=np.bool_) 
    new_labels = np.concatenate([lprefix, labels[128:]], axis=0)
    return {
        "input_ids": new_input_ids,
        "attention_mask": new_attention_mask,
        "input_features": item["input_features"],
        "whisper_attention": item["whisper_attention"],
        "codec_inputs": item["codec_inputs"],
        "whisper_mask": (new_input_ids == 151654).astype(np.bool_),
        "codec_mask": (new_input_ids == 151656).astype(np.bool_),
        "labels": new_labels,
    }
    

def write_inf(new_result, file_name):
    out_pkl_path = file_name.replace("bigchunk", "goodchunk")
    out_npy_path = out_pkl_path.replace(".pkl", "_metas.npy")
    length_list, pointers = [], []
    with open(out_pkl_path, "wb") as f:
        for item, lens in new_result:
            start_pos = f.tell()
            pickle.dump(item, f)
            pointers.append(start_pos)
            length_list.append(lens)
    nnmetas = np.stack([np.array(pointers), np.array(length_list)])
    np.save(out_npy_path, nnmetas)


def process_one_file(file_name):
    new_result = []
    metas = np.load(file_name.replace(".pkl", "_metas.npy"))
    f = open(file_name, "rb")
    for pointer in tqdm(metas[0]):
        f.seek(pointer)
        temp = pickle.load(f)
        temp = process_one_item(temp)
        new_result.append((temp, temp["input_ids"].shape[0]))
    write_inf(new_result, file_name)
        

# for onefile in tqdm(files):
#     process_one_file(onefile)
process_one_file("/inspire/hdd/project/embodied-multimodality/public/TTSBackbone/data_path/omni/dialect/sichuan/bigchunk_0004.pkl")