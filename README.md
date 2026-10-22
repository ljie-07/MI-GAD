# MI-GAD: Code for AAAI 2026 "Beyond Local Patterns: Multiscale Inconsistency Learning for Graph Anomaly Detection"



## Usage
```train
# Facebook
python run.py --dataset 'Facebook' --lr 2e-3 --epoch 100 --beta 0.2 
# Amazon
python run.py --dataset 'Amazon' --lr 2e-3 --epoch 100 --beta 0.3 
```


## Requirements
```
- Python 3.9
- PyTorch 2.0.0+cu118
- Scikit-learn 1.3.2
- Scipy 1.9.1
- Tqdm 4.64.1
```




## Citation

If you find MI-GAD useful in your research, we would greatly appreciate it if you could cite our work.

```bibtex
@article{lian2026migad,
  title   = {Beyond Local Patterns: Multiscale Inconsistency Learning for Graph Anomaly Detection},
  author  = {Lian, Jie and Wu, Zhihao and Lu, Jielong and Yu, Jiajun and Shen, Qianqian and Wang, Haishuai},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume  = {40},
  number  = {18},
  pages   = {15216--15224},
  year    = {2026},
  doi     = {10.1609/aaai.v40i18.38546}
}
```
