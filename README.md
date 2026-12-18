# dl-basics

딥러닝의 기본 아이디어부터 현대 LLM의 뼈대인 Transformer까지, 한 단계씩 직접 구현하며 따라가는 Jupyter notebook 시리즈입니다.

"데이터로 loss를 정의하고 gradient로 가중치를 고친다"(01)는 틀 위에서, "언어를 다음 단어의 확률로 모델링한다"(02~03)는 문제를 RNN → Attention(04) → Transformer(06)로 풀어갑니다. 05는 Transformer를 이해하는 데 필요한 부품(역전파, MLP, residual connection)을 정리합니다.

## Notebooks

| # | Notebook | 내용 | Colab |
|---|---|---|---|
| 01 | [Intro to Deep Learning](01_intro_to_deep_learning.ipynb) | 데이터 주도 접근, 데이터를 학습한다는 의미, MSE, normal equation, gradient descent | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/limJhyeok/dl-basics/blob/main/01_intro_to_deep_learning.ipynb) |
| 02 | [Language Modeling](02_language_modeling.ipynb) | 언어를 확률로 모델링한다는 개념, chain rule, N-gram LM과 그 한계 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/limJhyeok/dl-basics/blob/main/02_language_modeling.ipynb) |
| 03 | [RNN Language Model](03_rnn_language_model.ipynb) | word embedding, RNN, teacher forcing, perplexity, 문장 생성 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/limJhyeok/dl-basics/blob/main/03_rnn_language_model.ipynb) |
| 04 | [Seq2Seq & Attention](04_seq2seq_attention.ipynb) | RNN 번역(영→한), context vector의 병목, Bahdanau/Luong attention, BLEU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/limJhyeok/dl-basics/blob/main/04_seq2seq_attention.ipynb) |
| 05 | [MLP · Backprop · Residual](05_mlp_backprop_residual.ipynb) | 역전파 직접 구현, 단일 퍼셉트론의 한계, MLP, vanishing gradient, residual connection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/limJhyeok/dl-basics/blob/main/05_mlp_backprop_residual.ipynb) |
| 06 | [Transformer](06_transformer.ipynb) | self/multi-head attention, causal mask, positional encoding, 숫자열 뒤집기 학습, LLM과의 연결 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/limJhyeok/dl-basics/blob/main/06_transformer.ipynb) |

각 노트북은 블로그 시리즈 **딥러닝 기초**의 실습 코드입니다: https://jhyeok-dev.vercel.app/#/series/%EB%94%A5%EB%9F%AC%EB%8B%9D%20%EA%B8%B0%EC%B4%88

## 실행 방법

**Colab (권장)**: 위 표의 배지를 누르면 별도 설치 없이 바로 실행됩니다. 03, 04는 학습량이 있어 `런타임 → 런타임 유형 변경 → GPU`를 권장합니다.

**로컬**

```bash
pip install torch numpy matplotlib scikit-learn spacy nltk tqdm jupyter
python -m spacy download en_core_web_sm
jupyter notebook
```

데이터는 노트북 안에서 자동으로 내려받습니다.

| Notebook | Data |
|---|---|
| 02, 03 | Amazon product review (from [nyu-dl/AMMI-2019-NLP-Part2](https://github.com/nyu-dl/AMMI-2019-NLP-Part2)) |
| 04 | [OPUS OpenSubtitles v2018](https://opus.nlpl.eu/OpenSubtitles/corpus/version/OpenSubtitles) en-ko (Lison & Tiedemann, 2016) |
| 01, 05, 06 | 코드로 생성하는 합성 데이터 |

## References

- [CS231n: Convolutional Neural Networks for Visual Recognition](https://cs231n.github.io/)
- [NYU AMMI 2019 NLP Part 2 (Kyunghyun Cho)](https://github.com/nyu-dl/AMMI-2019-NLP-Part2)
- [bentrevett/pytorch-seq2seq](https://github.com/bentrevett/pytorch-seq2seq)
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
