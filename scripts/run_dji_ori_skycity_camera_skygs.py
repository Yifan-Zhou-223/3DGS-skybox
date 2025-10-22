# training scripts for the nerf-synthetic datasets
# this script is adopted from GOF
# https://github.com/autonomousvision/gaussian-opacity-fields/blob/main/scripts/run_nerf_synthetic.py
import os
import GPUtil
from concurrent.futures import ThreadPoolExecutor
import time
import itertools

# scenes = ["camera_6"]
scenes = ["camera_6_skymasks_from_segformer"]
# scenes = ["camera_0", "camera_1", "camera_2", "camera_3", "camera_4", "camera_5", "camera_6"]
# scenes = ["camera_6", "camera_1", "camera_2", "camera_3", "camera_4", "camera_5", "camera_0"]


factors = [2]

# output_dir = "outputs/Matrixcity-r1/no_init"
# output_dir = "output/dji_ori/skycity-r2-alpha-skybox-skymask-v3"
output_dir = "output/dji_ori/skycity-r2-alpha-skybox-skymask-from-segformer-100k-skygs-updated-optimized"
# output_dir = "output/dji_ori/skycity-r2-alpha-skybox-skymask-from-segformer-cubemap"
# output_dir = "outputs/dji_ori/skycity-r2-alpha-only"


dataset_dir = "/nas2/home/yifanzhou/datasets/DJI/skycity/developer_data/perspective_split"

dry_run = False

excluded_gpus = set([])


jobs = list(itertools.product(scenes, factors))

def train_scene(gpu, scene, factor):
    # # # # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python train.py -s {dataset_dir}/{scene} -m {output_dir}/{scene} --eval -r {factor} --port {6209+int(gpu)} \
    # # # # --densify_grad_threshold 0.0025"
    # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python train.py -s {dataset_dir}/{scene} -m {output_dir}/{scene} --eval -r {factor} --port {6209+int(gpu)} --enable_skybox --enable_skymask --sky_type gaussian"
    # # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python train.py -s {dataset_dir}/{scene} -m {output_dir}/{scene} --eval -r {factor} --port {6209+int(gpu)} --enable_skybox --enable_skymask --sky_type cubemap"
    # # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python train.py -s {dataset_dir}/{scene} -m {output_dir}/{scene} --eval -r {factor} --port {6209+int(gpu)} --enable_skybox --static_white_skybox"
    # # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python train.py -s {dataset_dir}/{scene} -m {output_dir}/{scene} --eval -r {factor} --port {6209+int(gpu)} "
    # print(cmd)
    # if not dry_run:
    #     os.system(cmd)

    # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python train_sky.py -s {dataset_dir}/{scene} -m {output_dir}/{scene} --eval -r {factor} --port {6209+int(gpu)} --enable_skybox --enable_skymask --sky_type gaussian --use_optimized_sky --sphere_radius 25.0 --sphere_center 0 0 0"
    # print(cmd)
    # if not dry_run:
    #     os.system(cmd)

    cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python render.py -m {output_dir}/{scene} -s {dataset_dir}/{scene} --skip_train --enable_skybox --enable_skymask --sky_type gaussian"
    # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python render.py -m {output_dir}/{scene} -s {dataset_dir}/{scene} --skip_train --enable_skybox --enable_skymask --sky_type cubemap"
    # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python render.py -m {output_dir}/{scene} -s {dataset_dir}/{scene} --skip_train --enable_skybox --static_white_skybox"
    # cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python render.py -m {output_dir}/{scene} -s {dataset_dir}/{scene} --skip_train "
    print(cmd)
    if not dry_run:
        os.system(cmd)
        
    cmd = f"OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu} python metrics.py -m {output_dir}/{scene}"
    print(cmd)
    if not dry_run:
        os.system(cmd)
    
    return True

    
def worker(gpu, scene, factor):
    print(f"Starting job on GPU {gpu} with scene {scene}\n")
    train_scene(gpu, scene, factor)
    print(f"Finished job on GPU {gpu} with scene {scene}\n")
    # This worker function starts a job and returns when it's done.
    
    
def dispatch_jobs(jobs, executor):
    future_to_job = {}
    reserved_gpus = set()  # GPUs that are slated for work but may not be active yet

    while jobs or future_to_job:
        # Get the list of available GPUs, not including those that are reserved.
        all_available_gpus = set(GPUtil.getAvailable(order="first", limit=10, maxMemory=0.5, maxLoad=0.5))
        all_available_gpus = set([1])
        available_gpus = list(all_available_gpus - reserved_gpus - excluded_gpus)

        # Launch new jobs on available GPUs
        while available_gpus and jobs:
            gpu = available_gpus.pop(0)
            job = jobs.pop(0)
            future = executor.submit(worker, gpu, *job)  # Unpacking job as arguments to worker
            future_to_job[future] = (gpu, job)

            reserved_gpus.add(gpu)  # Reserve this GPU until the job starts processing

        # Check for completed jobs and remove them from the list of running jobs.
        # Also, release the GPUs they were using.
        done_futures = [future for future in future_to_job if future.done()]
        for future in done_futures:
            job = future_to_job.pop(future)  # Remove the job associated with the completed future
            gpu = job[0]  # The GPU is the first element in each job tuple
            reserved_gpus.discard(gpu)  # Release this GPU
            print(f"Job {job} has finished., rellasing GPU {gpu}")
        # (Optional) You might want to introduce a small delay here to prevent this loop from spinning very fast
        # when there are no GPUs available.
        time.sleep(5)
        
    print("All jobs have been processed.")


# Using ThreadPoolExecutor to manage the thread pool
with ThreadPoolExecutor(max_workers=8) as executor:
    dispatch_jobs(jobs, executor)