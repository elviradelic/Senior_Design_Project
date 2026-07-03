import time
import multiprocessing

from campus_traffic.config import ENTRY_SOURCE, EXIT_SOURCE, EXIT_START_DELAY_SECONDS
from campus_traffic.live_stream import run_live_video_stream


def run_entry_camera():
    print("[DUAL] Starting ENTRY camera")
    run_live_video_stream(ENTRY_SOURCE, "ENTRY")


def run_exit_camera():
    print(f"[DUAL] EXIT camera waiting {EXIT_START_DELAY_SECONDS} seconds")
    time.sleep(EXIT_START_DELAY_SECONDS)
    print("[DUAL] Starting EXIT camera")
    run_live_video_stream(EXIT_SOURCE, "EXIT")


if __name__ == "__main__":
    multiprocessing.freeze_support()

    entry_process = multiprocessing.Process(target=run_entry_camera)
    exit_process = multiprocessing.Process(target=run_exit_camera)

    entry_process.start()
    exit_process.start()

    entry_process.join()
    exit_process.join()

    print("[DUAL] Finished")