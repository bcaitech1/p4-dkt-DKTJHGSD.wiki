
# Generalization w/ Multiple Models

### [DKT 1조] Github: [bcaitech1/p4-dkt-DKTJHGSD](https://github.com/bcaitech1/p4-dkt-DKTJHGSD)





# Leaderboard Score(50:50)

<img src="https://user-images.githubusercontent.com/45220862/122546065-89625b00-d069-11eb-8430-ad432146eb8c.png">

Public Score(83.55%), 4th → Private Score(84.64%), 2nd

## 팀원 소개
<img src="https://user-images.githubusercontent.com/45220862/122560723-e8c96680-d07b-11eb-9600-4fd7bec42843.png">

<img src="https://user-images.githubusercontent.com/45220862/122561215-8de43f00-d07c-11eb-81ad-9ee1b96b2724.png">

# 협업 환경


<img src="https://user-images.githubusercontent.com/45220862/122547272-d85cc000-d06a-11eb-85be-77bfb9549ca3.png">

>`code management` + `git project management tool`을 이용해서 우리가 대회에 참여하여 노력해온 것들, 고민한 것들을 기록

- `Git discussion`, `project tab`, `issue tab` 이용 협업 관리.
- Baseline 코드를 지속적으로 `refactoring`하여 협업하기 편하게 추가적인 모듈화 진행.
- 피어세션, 멘토링 세션 등 `회의록` 공유.

<img src="https://user-images.githubusercontent.com/45220862/122547278-db57b080-d06a-11eb-91bd-349b38a39d34.png">

>`Wandb visualization tool`을 이용해서 서로의 학습 환경을 공유 및 실시간 피드백이 용이하도록 했다.

## Our Works

## **Domain**

### **Deep Knowledge Tracing?**

AI을 이용하여 `사용자들의 지식 수준을 추적`하는 방법론

<img src="https://user-images.githubusercontent.com/45220862/122549349-55893480-d06d-11eb-95b6-9c7fa630db00.png">
### **Task?**

Iscream 교육 플랫폼에서 실시간으로 사용자가 문제를 풀이한 데이터를 이용하여 `binary classifier model`을 구현하고 **각 학생들이 주어진 문제를 맞출 확률을 예측**

## Pipeline

<img src="https://user-images.githubusercontent.com/45220862/122549329-528e4400-d06d-11eb-9772-7a8151a567b8.png">

## Given Features

<img src="https://user-images.githubusercontent.com/45220862/122547286-de52a100-d06a-11eb-9469-3089f7410c1f.png">



`userID` : 사용자의 고유 번호

`assessmentItemID` : 문항의 고유 번호

`testID` : 시험지의 고유 번호

`answerCode`: 사용자의 문항 정답 여부

`Timestamp` : 사용자가 문제 풀기 시작한 시점

`KnowledgeTag` : 문제 유형

## Data Augmentation

<img src="https://user-images.githubusercontent.com/45220862/122547294-e01c6480-d06a-11eb-8ef6-55409d520487.png">

### 1. Data Preparation

- **방법 :** sequence data 뒷단을 max_seq_len의 길이 만큼 잘라서 학습 데이터를 구축.
- **문제점 :** 앞단에 유효한 데이터를 전부 버리게 되어 안 그래도 적은 데이터의 양을 더 적게 만든다.

### 2. Use All

- **방법 :** 앞단에 잘린 데이터 또한 학습에 모두 사용하는 방식.
- **문제점 :** 나눠진 데이터 사이사이의 유효한 패턴을 사용하지 못하게 된다.
- Best AUC : `78.69%`

### 3. Use by window

- **방법 :** 잘린 데이터 사이사이의 유효한 패턴도 input data로 사용하고자 `sliding window` 기법을 추가.
- **문제점 :**  시험지의 마지막 문제가 아닌 시험지에 중간 혹은 더 심하면 시험지의 첫번째 문제에 대한 예측을 하는 data들이 생성될 가능성이 매우 높다.
- Best AUC : `81.93%`

### 4. Use by testID

- **방법 :** `testID` 별로 묶은 후 max_seq_len를 넘어가지 않는 선에서 시험지가 잘리지 않는 방향으로 input data를 생성.
- Best AUC : `82.83%`


<img src="https://user-images.githubusercontent.com/45220862/122547297-e14d9180-d06a-11eb-8d13-2ee1a89ee929.png">

>3, 4 방식을 사용할 경우, 데이터 전처리에 소요되는 시간이 상승한다. 이를 완화 시키고자 data augmentation과 user별 features 처리 과정에서 서버가 제공해준 `4개의 cpu core`를 모두 사용한다.


## **Feature Engineering**

### 1. Feature Extraction 기준

`user`가 제출한 주어진 `question`의 정답 여부를 예측하는 competition의 task를 고려하여 다음과 같이 기준을 정했다.

- `user`별 특징을 나타내는 feature
- `question`별 특징을 나타내는 feature

모델이 위의 두 가지 특징에 대한 정보를 모두 적절히 학습할 수 있도록 하는 것이 중요하다고 생각했다.

### 2. 최종 사용 Features

<img src="https://user-images.githubusercontent.com/45220862/122549369-591cbb80-d06d-11eb-9e14-69aff0031aea.png">

## Models

![](https://i.imgur.com/mv7RK2L.png)

>우리가 사용한 모델 별 AUROC (%) 

- DKT Task인 것과 sequence data인 것을 고려해 조사하고 사용한 모델들
- 무작정 사용하지 않고, 해당 모델들에 대한 이론 학습을 바탕으로 모델들의 **architecture component** (e.g. `hidden layer #`, `attention mask`, `attention head #`, `decoder`, `hidden state`) 등을 competition task와 dataset에 적합하게 조정하여 성능 개선하는 것이 목표
- 모델을 사용해보면서, **우리가 직접 개선점을 생각해내거나 시도해 볼 수 있을 아이디어를 바탕으로 구현**을 시도

### Model Description

- LSTM, LSTM-attention, BERT
    - **Motivation** : sequence data를 처리해야 하는 task였기 때문에, encoder를 통한 feature extraction 그리고 트랜스포머 기반의 모델을 사용하고자 했다.
    - **Implementation** : `torch.nn` 모듈 그리고 `hugging face` 라이브러리를 활용했다.
- LGBM
    - **Motivation** : Data를 Sequence로 잘라서 사용하면, Train data 수가 적어 parameter를 MLP로 인해 많이 요구하게 되는 DL method보다 ML 기반의 Model들이 좋은 성능을 낼 수 있을거라고 판단했다. 그 중 classifiaction task에 적합한 LGBM을 사용했다.
    - **Implementation** : 기존에 사용해오던 DL 기반의 알고리즘이 아닌 경우였기 때문에, 각 유저의 마지막 문제 정답 여부를 train set으로 사용한다는 것이 다른 점으로 확인했다. 이에 따라 과거의 축적된 정보를 model이 사용할 수 있도록 feature를 추가했다.
        - 직전 문제들 정보: `KnwledgeTag`, `character`, `duration`
        - 28일 이내에 풀었던 시험지들 정보: `testid`, `elapsed time`, `normalized_score`
- SAINT
    - **Motivation** : 문제 정보와 사용자 응답의 복잡한 관계를 찾아내기 위해 층을 여러개 쌓을 수 있는 `transformer` encoder-decoder 모델을 도입하였고 실험적으로 확인한 features을 통해 성능 향상을 이끌어 냈기 때문에 이번 task에 효과가 있을 것이라고 생각했다.
    - **Implementation** : Encoder 부분은 `testID`, `assessmentItemID`, `KnowledgeTag`, `augmentated features`를 임베딩 하여 넣어주고, Decoder 부분은 `encoder에 들어갔던 features` 와 `answerCode` 를 임베딩하여 넣어주었다. encoder, decoder 임베딩을transformer에 넣어주어 학습했다.
- Last Query Transformer
    - **Motivation** : Riiid competition 1st가 `multihead-attention transformer encoder`를 customize한 모델인데, attention score를 계산하는데 사용하는 query를 마지막 토큰 것만 사용해서 계산 시간복잡도를 줄일 수 있게되며, `max seq length`를 늘리는데 용이해지는 강점을 가진다. 마지막 query를 사용한다는 점은 우리가 수행하는 task가 결국 user의 `마지막 문항 풀이`에 대한 prediction이라는 점과 일맥상통한다고 생각했다. 또한우리는 이 강점을 통해서 우리 데이터셋의 max seq length를 늘려 `feature extraction을 좀 더 detail`하게 방향성을 가져갈 수 있을 것이라 생각했다.
    - **Implementation** : `nn.MultiheadAttention` 모듈을 사용해서 마지막 query에 접근한 뒤 encoder output이 해당 query를 기준점으로 구해지는 attention score를 기반하게 했다.
- Last-Nquery Transformer
    - **Motivation** : 기존의 Last-query model에서 마지막 query만을 사용하는 형식 대신, `마지막 N개의 query`를 같이 고려해서 압축된 하나의 query를 사용한다면 좀 더 `detail한 인코딩`이 가능할 것이라 기대했다.
    - **Implementation** : `1d-Convolution layer`를 통해 마지막 N개의 query를 합쳐서 하나의 query로 처리했다. 이에 따라 모델이 각 query를 조합하는 적합한 weight을 학습하도록 유도했다.
- Convbert
    - **Motivation** : 윈도우 슬라이딩 augmentation을 적용하지 않는 환경에서, `고정된 input sequence length으로부터 길이를 상이하게 조정`하여 feature extraction을 해준다면 max sequence length만을 고려한 인코딩하는 과정의 한계를 극복할 수 있을 것이라 생각했다.
    - **Implementation** : Bert의 encoder output을 `1d-Conv layer(kernel size=1,3,5)`를 `bottle neck architecture`로 구성해서 encoded output을 다시 sequential하게 처리하게끔 구성했다. parallel 한 hidden vector를 concat하고 다시 Linear layer, sigmoid function을 통해 binary prediction이 가능한 logit을 추출했다.
- LSTM-SAKT
    - **Motivation** : 이전에는 feature들을 임베딩 목적으로 continuous, categorical로 나눴다면, Attention module에 더 문맥적인 정보를 전달하는 것이 유용할 것이라 판단했다. 추출된 feature들에 대해서 문맥적으로 `query feature, memory feature`으로 나누고 그에 따라 각각 transformer의 query , (key-value)로 사용한 Riiid competition 2nd solution을 참고했다.
    - **Implementation** : 기본적으로 저자의 Riiid competition solution code와 technical report를 참고했고, 우리 데이터셋에 맞게 모델 하이퍼 파라미터를 튜닝하는 과정을 거쳤다.
- LANA
    - **Motivation** : `SRFE(Student related features extractor)`를 사용하여 학생의 고유한 속성을 추출한다. `Pivot module`로 학생들의 고유 특성 측면에서 LANA모델이 디코더를 변환하는데 도움을 준다. 이 SRFE method는 각각의 학생 관련 기능을 추출하여 `개인화된 KT`를 달성하는 어려움을 크게 줄인 최초의 제안인 것으로 소개되었기에 우리의 task에 새로운 insight를 제공하는 모델이 될 수 있다고 생각했다.
    - **Implementation** : 논문의 저자가 해당 모델을 구현한 코드를 공개한 github를 참고했다. 또한 이 코드들을 분석하면서 우리 pipeline에 맞게 수정했다.
- Pretrained Model ( Last-Query )
    - **Motivation** : 우리가 참여한 이 대회의 task와 데이터셋 특성이 `한 유저가 특정 시험 문제들을 풀이`하는데 과정에서 feature extraction이 가능한 것에 초점을 맞췄다. 이 관점에서, Riiid 대회에서 공개한 데이터셋의 경우, 우리가 사용한 데이터와 푼 문제 유형이나 시험지 구조는 다르다 하더라도 `풀이자의 특성을 반영할 수 있다는 핵심은 동일`하기에 pretrain weight을 사용할 수 있다면 우리 task에도 도움을 줄 수 있을 것이라 생각했다.
    - **Implementation** : 이 아이디어를 고안한 당시 best model이었던 last query 모델을 이용했고, riiid dataset로부터 우리가 기존 데이터셋으로부터 사용한 feature extraction method를 동일하게 적용하여 모델을 학습했다. 이후 우리의 학습환경으로 돌아와, 저장해놓았던 pretrain weight을 load하여 `transfer learning`을 진행했다.

## Score Improvement Strategies

### 1. **Pseudo Labeling**

- model 성능 향상을 위해 data를 증가시키는 방법을 사용

    valid auc : `84.44%` → `84.80%` 증가

- 하나의 model로 재귀적인 Labeling을 하는게 아니라 이미 Leader Board 상 `높은 accuracy`를 가진 model (0.7833 accuracy)을 사용하면 `Data 증가, noise 감소` 모두 만족할 수 있다고 가정
    - Leader Board auc를 기준으로 할 경우, 어떤 threshold를 기준으로 0과 1을 구분해야 하는지 판단할 수 없어 acc를 기준으로 선택)

    valid auc : `84.44%` → `84.93%` 증가

### **2. Ensemble Strategy**

### 1) **Soft Voting**

<img src="https://user-images.githubusercontent.com/45220862/122549925-fed02a80-d06d-11eb-84fe-cafe86b7a865.png">

### 2) **Hard Voting → Soft Voting**

- Soft Voting을 사용하면, 잘못 예측을 한 모델이 노이즈가 될거라 가정

    → 0.5 Threshold 기준 `Hard Voting`으로 1에 대한 예측, 0에 대한 예측을 그룹화 한 뒤 다수 의견을 가진 그룹만 `Soft Voting`

<img src="https://user-images.githubusercontent.com/45220862/122549935-0099ee00-d06e-11eb-9476-1d5f93682ae6.png">

### 3) **Correlation matrix → Clustering → Power Ensemble**

- Leader Board `auc 0.82` 이상 모델들 선택 후 `Correlation Matrix`를 사용하여 상관관계에 따른Clustering 진행
- 각 Cluster의 `제곱 평균` 값을 구하고 서로 다른 Cluster 간 `Soft Voting` 진행

<p align center><img src="https://user-images.githubusercontent.com/45220862/122549940-01cb1b00-d06e-11eb-81ec-f50d4c694ec3.png"></p>

---

## 시도했으면 좋았을 것들

- 서로간 학년(difficulty)이 많이 차이나는 문제를 푸는 동시 접속 유저가 존재했던 케이스를 분리하여 학습
- OOF 스태킹 앙상블에서 meta classifier를 우리가 사용했던 LGBM을 통해 구현해보기 —> 기존의 단순 output logit이 아닌 앙상블 학습 과정을 통해 보다 높은 score를 확보할 수 있을 것이라 기대.
- 연속형 feature을 임베딩하는 과정을 단순 linear 모듈로 통과하는 기존 방법 대신, 윈도우 기반의 임베딩 알고리즘 구현해보기 —> 보다 연속형 feature를 capture하는데 더 효과적일 수 있다고 생각.
- Riiid dataset을 pretrain한 모델을 teacher model로 삼고 우리 task 모델을 student model로 선정하여 knowledge distillation method 사용해보기.
- LSTM-LSTMATTN: 문제를 풀 때 지식이 오르는건, 한 문제가 아니라 여러 문제를 풀었을 때 지식의 발전이 있을거라는 가정 → 문제 푼 이력을 sequence 순서도 고려해 LSTM으로 sequence 정보를 압축 시킨 뒤, LSTMATTN 층을 통과시켜 학습




## 회고
### 백서윤

- **깃 활용 잘하기**
git의 단순 코드 업로드 이외에 다양한 기능들을 활용하지 못하는 것이 아쉬웠습니다. 그래서 이번 프로젝트에서는 협업을 위한 git활용과 code관리 보고 싶었습니다. git의 discussion tab과 issue tab, project tab을 모두 활용하여 git의 다양한 기능을 활용해보았고, code관리 또한 pull request를 사용하며 서로의 코드를 공유하며 프로젝트를 진행하였습니다. 깃에는 더 많은 기능들이 있지만 git을 활용한 협업의 큰 흐름을 이해하는데에 많은 도움이 되었다고 생각합니다. 더 많은 기능들도 추후에 활용해보아야겠습니다.
- **효율적인 협업**
git을 잘 활용하여 서로의 실험과 회의 내용들을 포함한 전반적인 흐름을 잡아가며 프로젝트를 진행하기 좋았습니다. 특히 project tab에 매 주차마다 project를 생성하고 idea, to do, in progress, done으로 나누어 정리한 부분과 리더보드 전용 discussion을 만들어 리더보드 제출내역에 번호를 붙이고 해당 내용을 함께 작성하여 서로의 제출을 공유하고 분석할 수 있었더 점이 효율적인 협업에 큰 이바지를 했던 것 같습니다.
- **시각화 및 데이터 분석(EDA)**
지난 stage에서 가설세우기와 결과 분석을 잘 하지 못한 점이 아쉬워 이번 stage에서는 가설과 결과분석을 잘 해보고 싶었습니다. 사실 정말 귀찮고 재미도 없고(?) 시간이 많이 드는 부분이기 때문에 미루던 것이었는데, 이번 stage에서 EDA를 많이 해보면서 EDA의 결과가 항상 좋은 insight와 성능 향상으로 이어지는 것은 아니지만 근거 없는 무지성 실험에서 한 발 멀어지기 위해서 필수적인 관문이라는 것과 시간이 좀 들지만 오히려 이것이 좋은 방향성을 제시해주어 결과적으로 시간을 아낄 수 있는 일이라는 것을 알게 되었습니다.
- **스토리있는 실험하기**
스토리있는 실험을 하지 못한 이유 중 커다란 부분은 대회에 대한 강박과 원인결과에 대한 분석의 부족이었다고 생각했습니다. 그래서 이번 대회는 한 달이라는 시간이 주어졌으니 스코어만을 쫓는 강박에서 조금 벗어나 과정에 집중하고자 노력했고, 원인결과를 생각해보려고 했습니다. 이를 위해 EDA에도 시간을 투자해보았고 덕분에 이전보다는 더 이유있게, 스토리있게 대회를 진행할 수 있었던 것 같습니다. 
- **모델 architecture 부분에 집중해보기**
이 부분에 있어서 아직 아쉬움이 많습니다. 논문을 읽고 처음부터 끝까지 구현해보는 것이 목표였는데 architecture자체를 건들여보긴 했지만 맨 처음부터 구현하며 완전한 내 것으로 만들지는 못했습니다. 이제 대회도 끝났으니 대회가 아닌 개인시간을 투자해 논문을 처음부터 구현해보는 연습을 하고 싶습니다.
- **기록 잘하기**
이 부분은 저희 팀의 효율적인 깃 활용이 많이 채워준 것 같습니다. 이제 혼자서도 팀플을 진행했던 것와 같이 기록을 잘하는 습관만 만들면 될 것 같습니다 ㅎ
- **좋은 시너지를 내어 많이 배우고 끝까지 잘 마무리하기**
좋은 팀원들을 만나 지식적인 부분부터 팀플에 대한 태도까지 많은 부분에 영향을 받은 것 같습니다. 모두 열정적으로 임하고 서로의 지식을 나누고 묻고 배우면서 한 층 더 성장할 수 있었고, 협업의 의미를 몸소 체험할 수 있는 팀플이었습니다. 항상 힘차고 좋은 팀 분위기 덕분에 가장 지칠 수 있는 5개월의 마지막 팀플을 즐겁고 보람차게 마무리할 수 있었던 것 같습니다. 그리고 이러한 영향들이 좋은 성적으로도 이어진 게 아닌가 싶습니다. 
- **추가**
이번 대회 시작 이전에 생각해둔 것은 아니였지만 항상 무언가가 정리되어있고 갑작스러운 발표에도 물흐르듯 진행하시는 저희 팀장님과 멘토님을 보면서 지금 당장은 아니더라도 발표와 정리에 능숙한 사람이 되는 연습을 해봐야겠다고 다짐했습니다. 

좋은 팀원들을 만나 좋은 영향을 많이 받았습니다! 제일 힘이 빠질 5개월의 마지막 한 달을 힘들다는 생각없이 즐겁게 잘 마무리할 수 있었던 건 이 팀이 아니였다면 불가능했을 거예요! 코로나의 영향으로 오프라인으로 자주 보지 못한 점이 아쉽습니다. 인원 제한이 풀리면 저희 꼭 단체 회식해요 !! :grinning_face_with_star_eyes: 





### 이수연
지난 Stage를 마무리하면서, 이번 Stage에서 하고 싶은 일들을 정리했었고, 이를 바탕으로 Stage 4의 성공을 정의했습니다. 제가 정의했던 이번 Stage의 성공과 각 항목에 대한 개인적인 점수는 다음과 같습니다. 

- **WandB 활용해서 모델 파라미터 찾는 것 자동화 (Stage 1 때 적용했던 것) 70%**
찬형님께서 WandB Sweep을 적용해서 파라미터 찾는 것을 자동화해주셔서 팀 단위에서는 파라미터 자동화를 어느 정도 사용하였으나, 개인적으로 사용법을 익히지 못해서 70%를 주었습니다. 그래도 적용이 크게 어렵지않다는 것을 알게 되어, 나중에 활용해보고 싶습니다.
- **더 나은 실험 관리 (naming convention 등) 100%**
이번에는 Wandb에서 각 실험의 특징마다 실험의 이름들을 바꿔가면서 기록을 진행하였고, 재사용성을 고려한 코드 리팩토링 덕분에 사용했던 모델, 하이퍼파라미터, 피처들이 모두 argument로 사용되어 Wandb에 자동적으로 기록되어 실험을 비교하거나 팀원들과 공유하기 용이했습니다. 특히 제출했던 실험들은 따로 번호를 붙여서 서로 좋은 파라미터들을 공유하기 편했다고 생각합니다.
- **새로운 아이디어 바탕으로 딥러닝 모델 ‘직접’ 고치거나 구현해보기 40%**
지난 stage 때 딥러닝 모델의 구조를 뜯어보거나 이해하는 과정이 없었어서 아쉬웠던 마음을 바탕으로 딥러닝 모델을 직접 고쳐보고 싶다는 계획을 세웠었습니다. 비록 딥러닝 모델을 처음부터 끝까지 직접 구현해 보지는 못했지만, lastquery 모델에서 query vector를 뽑는 방식을 바꿔 보고, 마스크를 적용해보면서 딥러닝 모델을 저번 stage보다는 다루어보았다는 점에서 40%를 주었습니다. 
- **가설이 있는 실험, 결과 분석 및 문서화 60%**
Wandb를 통해 실험을 관리해서 그 결과에 대한 이유를 분석하기까지 했으나, 체계적인 문서화가 부족했다고 생각합니다. 원인과 결과가 되는 실험들의 흐름을 포착할 수 있게 문서화를 했었으면 좋았을 것 같다는 생각에 60%를 주었습니다.
- **웹서버에 결과물 뭔가를 올려보면 좋겠음 0%**
이번 스테이지에서 서빙 강의가 제공되긴 했지만, 팀이 합의해서 서빙보다는 대회에 집중하는 방향을 선택했기 때문에 서빙을 해보지는 못했습니다. 비록 0%이긴 하지만, 팀이 합의해서 내린 결정이라 괜찮다고 생각하고, 그래도 시간이 너무 오래 지나기 전에 강의를 참고해서 모델을 웹에 올려보고 싶습니다.
- **온라인이지만 재미있는 팀플 하기 100%** 
재미있는 팀플을 위해 TMI로 피어세션을 시작하기도 하고, gather town을 통해 게임을 하기도 했습니다. 팀원 모두 적극적으로 소통하려고 노력해 주시고 활발하게 의견도 공유해주셔서 재미있는 팀플을 할 수 있었습니다.

부스트캠프의 마지막 스테이지에서 좋은 팀원 분들을 만나, 다양한 아이디어를 실험할 수 있는 환경이 갖춰졌고, 그 덕분에 좋은 결과까지 얻은 것 같아 팀에게 너무 감사합니당!! 수고하셨고 마지막 네트워킹 데이까지 잘 마무리해서 다들 좋은 결과 있었으면 좋겠어요! 


### 이준호
제가 정의했던 이번 stage의 성공과 각 항목에 대한 개인적인 점수는 다음과 같습니다

- 하나의 아이디어라도, 완벽하게 이해하기. (90%)
    - 우리의 가설과 eda를 통해 나온 수치들을 바탕으로 feature engineering과 modeling을 진행하여 이해력 관점에서는 높은 점수를 주고 싶습니다. 하지만 대회 막바지에 가서 순위권(높은 순위권을 유지함)을 유지하고자 하는 바람에 완벽한 이해 보단 성능을 위해 받아드려 사용한 개념들도 있기 때문에 90%를 줬습니다.  
- 우리의 아이디어를 논리있게 말할 수 있는 실험들을 하기. (100%)
    - 위에서 언급 했다시피 우리의 실험은 가설과 eda를 통해 나온 수치들을 바탕으로 진행되었기 때문에 그 누가 물어봐도 논리적으로 대답할 수 있다고 생각하여 100%를 줬습니다.
- 성능이 잘 안나왔다고 기 죽지 않고 열심히 하기. (30%)
    - 사실 성능이 낮은 적이 많지가 않았기 때문에 이러한 시련(?)을 많이 겪어 보지 못한 관계로 30%를 줬습니다. 
- 깃허브를 활용한 협업능력 키우기. (100%)
    - 좋은 리더와 적극적인 팀원들을 만난 덕분에 다들 깃허브가 처음임에도 불구하고 주도적으로 활용했다고 생각합니다. 비록 아직 많이 부족하다고 생각하지만 프로젝트 시작과 끝에 나를 비교했을때 확실히 깃허브 활용에 두려움이 많이 덜어졌다고 생각하게 되어 100%를 줬습니다.

최고의 팀원들과 최고의 멘토가 배정되어 최고의 결과를 얻은거 같아 매우 감사하게 생각하고 있습니다. 이정도 멤버면 네트워킹 데이 걱정 단 1 밀리그램도 없습니다. 모두들 진심으로 응원합니다! 화이팅!



### 이태환
- 생각만 하지 말고 바로 실험에 옮기기
  - 일단 머리 속에 아이디어가 떠올랐으면, 바로 Feature로 추출하거나 model로 만들어서 구현을 진행했습니다. 좋은 결과로 나온 것도 있었고, 가설과는 다르게 결과가 안 좋았던 적도 있었지만 좀 더 깊은 사고력 형성에 도움이 되었습니다.
- 좋다고 받아들이지 말고, 그 이유에 대해 추측하기
  - Kaggle 대회나 DKT 관련 논문을 찾아보면서 여러 model 구조에 대해 공부하였고, 또 대회에 적용하였습니다. 그러나 단순히 적용하는게 아니라, 왜 이 model 구조가 좋은 결과로 나타나는지 팀원들과 끝없는 토론을 진행하였습니다. 덕분에 이번 Stage는 model 구조에 대한 이해가 조금 더 깊어질 수 있는 값진 기회가 됐다고 생각합니다.
- 끊임 없는 의사소통을 통한 협업하기
  - 학교 다닐 때는 협업에 대해 안 좋은 경험이 많았지만, 이번 만큼 엇나가는 톱니바퀴 없이 자연스럽게 흘러가는 협업이 없었습니다. 그 중심에는 Github의 여러가지 기능이 한 몫을 담당했습니다. 모두 결과를 공유하고, 그에 대해 생각하고 말하는 과정을 모두 기록하여 좀 더 나은 Feature를 찾는데 굉장히 큰 도움이 되었습니다. 좋은 리더 덕분에 리더로써의 역할, 팀원으로써의 역할 모두 배울 수 있었습니다.
- 수업 좀 열심히 들어라...
  - 이번 대회에서 특히 항상 3등 안에 들었던 등수 때문인지, 대회에 더 집착하고, 강의에는 약간 소홀했습니다. 혼자서 밤새면서 아득바득 생각한걸, 강의에서 알려줬던 것도 꽤 있어(약간 허무하기도...) 시간 활용이 완벽하지 않았던 것 같기도 합니다. 강의를 좀 더 열심히 들었으면, 1등 할 수 있었을텐데... 아쉬움이 듭니다.(조류 팀은 이겼는데!, 양서류 팀한테 지다니....)
- 잘 모르더라도 공부해서 시도 하기
  - 이번 대회에서 대부분의 팀이 LGBM으로 좋은 결과를 얻었다고 들었습니다. 그러나 저는 정형 데이터를 해본적도 없고, 더욱이 LGBM은 써본적도 없어 쓰자는 생각을 못 했습니다. 대회 막바지가 와서야 부랴부랴 LGBM을 써봤습니다. 성능이 잘 나온 것에 한번, 이걸 이제야 했다는 것에 한번 놀랐습니다. 앞으로는 내가 부족한 분야라도 기피하지 말고, 필요하다면 하는 그런 개발자가 되야겠습니다.
- 논문 많이 읽기
  - 제가 아직 부족하여 잘못 생각하는 걸 수도 있지만, 딥러닝 분야는 특히 여러 논문을 읽고 그 컨셉을 이해하는 것이 중요하다고 생각합니다. NLP에서 나왔던 Attention이 Vision, 추천, 더 나아가서는 RL에 까지 쓰이는걸 보면 model 구조는 어느 한 분야만 적용되는게 아니라, 여러 분야에서 적용될 수 있다고 생각합니다. 다른 조원들이 각자 맡은 DKT model의 논문을 읽을 때, 저도 좀 더 시간을 투자하여 논문을 읽었으면 제게 큰 도움이 됐을텐데... 아쉽습니다.

개인 회고라서 후회하는 부분도 적긴 했지만, 사실 이번 대회는 정말 노력을 많이 했고 결과도 만족스럽습니다. 아쉬운 부분은 열정적인 팀원들과 헤어진다는 점, 한달 이라는 시간이 매우 짧았던 점, 코로나라서 오프라인으로 만날 기회가 적었다는 점 뿐인 것 같습니다. 모두 좋은 결과가 있으면 좋겠고, 각자 최고의 자리에서 나중에 만나서 술 한잔 하면 좋겠습니다.


### 주찬형
- 개인 역할 명확하게 하기 : 
    - 이전 대회에서 점수를 쫓다 자신의 역할을 명확하게 이해하고 다음 방향을 잡는데 많은 노력을 기울이지 못했습니다. 자신이 하고 있는 일들에 대해서 잘 이해해야 더 견고한 계획이 가능하다고 생각해서 이번 대회에서는 이 부분에 잘 신경써보자고 다짐했습니다. 
    - 특히, 저번 대회에서는 성능이 좋은 모델을 찾아야한다는 강박 관념에, 모델 사용에 다소 맹목적인 부분이 없잖아 있었습니다. 이번 대회의 저는 100% 이 부분에 대해서 집중하고 잘 이해했다고는 할 순 없다고 판단을 내리지만, 분명히 특정 모델을 튜닝하기 전에 이 모델의 어떤 architecture component가 학습 및 추론 패턴에 영향을 끼칠 수 있는지 이해하려고 많이 노력한 것 같습니다. 
    - 이에 따라 자연스럽게 저는 모델 구현 쪽에 비교적 초점을 맞춰 역할을 수행한 것 같습니다. 모델의 feature extraction part를 어떻게 구성해야 task의 특정 부분에 집중하게끔 구성할 수 있는가 reference들을 참고하면서 코드를 덧붙이는 과정을 거쳤습니다.
    - 사실 결론적으로, 여러 모델들에 대해서 동일한 시간과 투자를 하지 못했고 (개인 역량 부족), 팀 전반적으로 점수를 올리거나 성능 개선에 기여한 바가 크지는 않습니다! 하지만 저만의 story를 만들어가려는 노력에 저는 10...0점을 주고싶습니다..!!
- 깃헙 같은 협업 툴 활용하기 :
    - 깃헙과 같은 협업 툴에 익숙하지 못해왔던 저를 반성하며 이번 대회에서는 더 나아진 부분이 있어야지 결심했습니다. 다소 다른 개발작업과 달리 competition을 위한 협업 과정이라 이 부분을 어떻게 코드 관리, 버전 관리로 녹아낼 것인가 고민을 많이 했습니다.
    - 하지만 암묵적인 팀장 (이수연 캠퍼)의 지도(?)하에 이 과정이 일사분란에 진행되었습니다. 제가 직접 시행착오를 겪어가며 깃에 대해 익히는 것도 중요하지만, 눈 앞에서 능숙하게 관리, 감독하는 팀장을 보며 많이 배웠습니다.
    - 이전 대회에서는 단순한 저장소로 깃을 사용했는데, 이번에는 많은 부분은 아니지만 우리만의 베이스라인 코드에서 필요할 것 같은 기능들을 추가하고 구현하여 argument로 구성하고, sweep config를 따로 구성해줘서 그 기능을 on/off로 달아주어 pull request하는 과정까지 경험해보았습니다. 
    - 이 경험들을 단순히 이번에서 끝낼 것이 아니라, 지금까지 미뤄왔던 로컬 폴더에 있는 저의 학교 프로젝트, 연구 프로젝트에서 고생하며 작성했던 코드덩어리들을 이쁘게 내 repository에 올려보자는 결심, 자신감이 생겼습니다. 바로 실천에 옮겨보려 합니다.
- 모델에 대해 이해하고 추가적으로 구현 거리 만들어보기 : 
    - DKT 논문들이 생각보다 많지 않아 사실 큰 부담없이 가능했던 것 같습니다. 단순히 코드 구현으로 뛰어들기 전에, reference의 저자들이 작성한 paper, technical report 등을 읽어가면서 먼저 내가 이해한대로 구현해나갔습니다. 
    - 사실, 이 과정을 거치면서 component를 내 입맛대로 바꿔가보기도 하고, 인코더 구성도 바꾸는 등등 이미 존재하는 API 소스코드들을 읽어가면서 이해해온 시간들이 값지다고 느꼈습니다. 한 번 이해하고 나니 그 다음 내가 원하는대로 변경하는 것은 그렇게 어렵지 않았습니다.
    - 하지만 문제는... 제 생각도 그렇고 논문의 내용도 그렇고 우리 task, 데이터에 맞게 적절한 모델 아키텍쳐를 구성하는 일은 별개의 일이라 느꼈습니다. 바꾸는 족족 성능이 떨어졌기 때문입니다!!
    - 하지만 실날같은 개선 사항이 있다면 그를 기반으로 하며 꾸역꾸역 최대한 성능을 올려갔던 경험이 있습니다.. 이후 다른 대회나 모델을 만지는 일이 있다면 더 능숙하게 할 수 있을 것이란 자신감이 생겼습니다.
- 결과 분석 및 시각화를 통해 추가적인 아이디어를 제안하기: 
    - 이전 대회에서는 다소 학습 시간이 꽤 걸렸기 때문에, 모델의 inference 패턴을 시각화하여 다음 개선사항을 설계하는 과정이 꽤 유용했습니다. image segmentation 대회때는 비교적 간단해서 활용하는게 가능했는데, object detection 대회때는 bbox가 겹치고 불분명하게 시각화되어 그 부분을 인지하는 것이 어려웠던 기억이 납니다.
    - 하지만 dkt 대회에서는 이 부분이 그렇게 어렵지 않았을 것이라 생각했음에 불구하고 (logit hidden state=1, binaray prediction), 이 부분에 크게 신경쓰지 않았습니다. 아쉬운 부분으로 남습니다. 
- 기록하기 : 
    - 워낙 기록, 깃 관리 지속적인 성실함 그리고 꼼꼼함을 요구하는 작업을 기피하던 성격을 가지고 있고, 이 부분을 개선하고 싶다는 생각에 이번 팀에서 서기로 자발 지원했습니다.
    - 다른 팀의 서기들(?)이나 기록적인 결과물을 보면 notion, git readme, wiki 등 활용해서 디자인도 깔끔하게 내용을 잘 담아내는데, 이 부분은 아직 큰 개선은 없는 것 같습니다. (그래도 그렇게 하기싫어했던 readme 작성을 이번엔 해냈습니다)
    - 이 부분도 앞서 언급한 깃에 익숙해지자는 회고 사항과 더불어, 직접 내 결과물들에 대해서 기록하는 것에 바로 실천에 옮길 생각입니다. 녹슬지 않도록, 지속적으로 결과물을 남길 수 있도록 노력하려 합니다.
    
### 진소정
- 효율적인 협업 환경
  - 개인적으로 GitHub를 사용하면서 레포 개념으로만 사용을 했는데 이번 프로젝트에서 GitHub의 다양한 기능들을 사용할 수 있었습니다. Discussions, Projects 탭 기능을 이용하여 프로젝트 상황을 공유를 했습니다. 특히 칸반보드 형식을 이용하여 week 기준으로 나누어 할 일들을 정리하고 진행 상황들이 실시간으로 공유되는 점이 좋았습니다. 이 경험이 나중에 프로젝트 진행을 할 때 큰 자산이 될 것이라 생각이 듭니다. 더불어 화이팅 넘치시는 최고의 팀원분들 덕분에 저도 따라 힘내서 같이 할 수 있었습니다.

- 모델 학습 과정
  - feature 추가 후 긴 학습 시간으로 인해 빠른 시간내에 다양한 결과를 도출해지 못했던 점이 있었습니다. 빠르고 다양한 결과를 도출해내기 위해 소규모 데이터 셋를 만든 후 학습하는 것을 생각해내지 못한 점이 아쉬운 점입니다. 

- 논문 리딩 및 구현
  - 논문을 읽고 해당 모델 구조를 구현해나가는 경험을 했습니다. 처음에는 잘 이해하고 구현을 진행한줄 알았는데 feature engineering 과정에서 생긴 feature들이 추가된 데이터를 잘못 이해하여 잘못된 학습을 했었습니다. 또한 decoder에만 들어가야 할 정보가 encoder에도 들어갔던 경험이 있었습니다. 결국에는 잘못된 점들을 고치긴 했지만 처음부터 제대로 구현을 했다면 좀 더 좋은 성능을 이끌어 내지 않았을까는 아쉬움이 남습니다.
  - SAINT를 구현하면서 후속 논문인 SAINT+ 를 구현하고 싶다는 마음을 가지고 있었지만 data 특성의 이유로 문제 푸는 시간의 사이 시간들을 구하지 못하여 SAINT+를 구현해보지 못한 점이 아쉽게 남습니다. 

