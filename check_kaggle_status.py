import os, time
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

kernel = "scottmills306/emt-mamba-3-plugin-training"
for i in range(6):
    status = api.kernels_status(kernel=kernel)
    print(f"Check {i+1}: {status.status} | {status.failureMessage or 'no error'}")
    if status.status not in ("RUNNING", "PENDING", "QUEUED"):
        break
    time.sleep(10)
print(f"Final: {status.status}")
