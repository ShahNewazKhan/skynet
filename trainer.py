import subprocess
import time
import logging
import pandas as pd
import matplotlib.pyplot as plt
from multiprocessing import Process, Value, set_start_method

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# When you fork a process that has already initialized CUDA, 
# you can run into issues because the child process inherits 
# the CUDA context from the parent, which can lead to unexpected behaviors.
set_start_method('spawn', force=True)
# To resolve this, we set the start method for multiprocessing to 'spawn'. 
# This will ensure that each process starts fresh and initializes its own CUDA context.
# We need to ensure that everything that uses CUDA (like trainer.train()) 
# is called only after this change in start method.

def train_model(training_complete_flag):
    # Initialize trainer here to avoid CUDA issues
    # as keeping this in the global scope will cause the trainer 
    # to be initialized twice since we are using multiprocessing
    # to collect GPU data and train the model in parallel.
    from train import trainer 
    try:
        logger.info("Training started...")
        trainer.train()
        logger.info("Training completed!")
    except Exception as e:
        logger.error(f"Error during training: {e}")
    finally:
        # Signal that training is complete
        # to flush the GPU data collection process
        training_complete_flag.value = 1 

def get_gpu_data():
    cmd = "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits"
    output = subprocess.check_output(cmd, shell=True).decode("utf-8")
    utilization, memory_used = output.strip().split(", ")
    return int(utilization), int(memory_used)

def collect_data(training_complete_flag, interval=10):
    data = {'time': [], 'utilization': [], 'memory_used': []}
    
    # Keep collecting data until the training_complete_flag is set
    while not training_complete_flag.value:
        try:
            utilization, memory_used = get_gpu_data()
            data['time'].append(time.time())
            data['utilization'].append(utilization)
            data['memory_used'].append(memory_used)
        except Exception as e:
            print(f"Error collecting GPU data: {e}")
        time.sleep(interval)
    
    df = pd.DataFrame(data)
    plot_data(df)

def plot_data(df):
    fig, ax1 = plt.subplots()

    color = 'tab:red'
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Utilization (%)', color=color)
    ax1.plot(df['time'] - df['time'].iloc[0], df['utilization'], color=color)
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Memory Used (MiB)', color=color)
    ax2.plot(df['time'] - df['time'].iloc[0], df['memory_used'], color=color)
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    
    # Save the figure as a .png file
    fig.savefig('gpu_metrics.png')

if __name__ == "__main__":
    # Shared flag to signal when training is complete
    training_complete_flag = Value('i', 0)
    
    # Create seperate processes for training & collecting GPU metrics
    train_process = Process(target=train_model, args=(training_complete_flag,))
    metrics_process = Process(target=collect_data, args=(training_complete_flag, 2))
    
    # Start both processes
    train_process.start()
    metrics_process.start()
    
    # Wait for both processes to complete
    train_process.join()
    metrics_process.join()