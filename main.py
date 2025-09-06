import kaggle
from pathlib import Path
from pathlib import Path
dir_path = Path(__file__).parent

def install_dataset():
    data_path = dir_path / 'data'
    data_path.mkdir(exist_ok=True)
    print(data_path)
    if any(data_path.iterdir()):
        print('dataset is already downloaded')
        return
    kaggle.api.dataset_download_files("mlg-ulb/creditcardfraud",path='./data', unzip=True)
    print('dataset is downloaded from kaggle')     



install_dataset()

from src.training import create_score

create_score()