# RxRx3-core 표현형 기반모델 비교 — DINO-BoC vs OpenPhenom-S/16

RxRx3-core (222,601 웰, 6채널 Cell Painting, HUVEC) 위에서 두 표현형 기반모델을
**같은 평가 하네스로** 비교한 기록이다. 평가는 Recursion 의 EFAAR_benchmarking
을 그대로 쓴다.

핵심 설계: **파이프라인을 임베딩 parquet 에서 자른다.** 모델마다 추론 코드는
달라도, 정렬·집계·채점은 한 벌만 존재한다. 배치 보정 축의 효과(+0.498)가 모델
교체 효과(+0.091)보다 훨씬 크기 때문에, 두 사람이 각자 파이프라인을 짜면 모델
차이가 아니라 코딩 차이를 재게 된다.

**설계 근거·함정·전체 결과는 [`harness/REFERENCE.md`](harness/REFERENCE.md) (682줄)
에 있다. 코드보다 그 문서를 먼저 읽는 쪽이 빠르다.**

## 비교 대상

| | OpenPhenom-S/16 | DINO-BoC |
|---|---|---|
| 구조 | CA-MAE, ViT-S/16 | channel_adaptive_dino_vitl16 |
| 파라미터 | 약 25M (인코더, 모델 카드 기준) | 302.8M |
| 출력 차원 | 384 | 1024 |
| 채널 처리 | 채널 비의존 | 채널별 개별 인코딩 (Bag of Channels) |
| 사전학습 | RxRx3 + JUMP-CP | ExtendedCHAMMI |

OpenPhenom 은 **평가셋의 원본 데이터셋으로 학습했다.** 홈그라운드 이점이 있다는
뜻이고, 이 비교에서 그 사실은 숨기지 않는다.

차원 차이를 통제하기 위해 BoC 1024차원을 PCA 로 384차원에 투영한 arm 을 함께
돌린다 (`harness/make_pca384.py`, 상위 384개 성분이 분산의 97.4% 를 담는다).

## 결과 요약

**유전자-유전자 (known-relationship recall, TVN 정렬):** BoC 가 CORUM·hu.MAP·
StringDB 에서 100/100 복제로 이기고, Reactome·SIGNOR 에서는 진다. 다만 같은
조건에서 **정렬 방식을 pcacs → TVN 으로 바꾸는 쪽(+0.054)이 12배 큰 모델로
바꾸는 쪽(+0.023)보다 CORUM 에서 더 크다.** 공짜인 축이 더 많이 번다.

**화합물-유전자 (DTI):** 세 설정 모두 자기 셔플 베이스라인을 17~31σ 로 상회하지만
(벤치마크는 작동한다), **모델 사이는 어느 지표에서도 갈리지 않는다.** 9개 농도
중 3~4개만 BoC 쪽이고 |차이/sem| 이 1.1 을 넘지 않는다.

> 두 축이 반대로 간다. 파라미터 12배는 한 축에서 조건부로 조금 벌고, 다른 축에서는
> 아무것도 못 번다.

표와 그림은 [`results/figures/`](results/figures) 에 있다.

### 통계에 관한 주의

DTI 의 시드별 표준오차는 임베딩과 맵을 고정한 채 샘플링만 흔든 값이라 비현실적으로
좁다. 같은 모델 쌍·같은 지표가 농도 0.025 에서 **+32.5σ**, 농도 10.0 에서
**-12.1σ** 로 나온다 (`results/figures/tbl6_dti_flip.png`). 그래서 보고용 숫자는
**농도를 복제 단위로 본 집계**(`results/dti/paired/*_byconc.csv`)를 쓴다.

마찬가지로 재현율 비교에서도 두 모델의 주변 sd 가 아니라 **짝지은 차이의 sd** 를
쓴다. 같은 부분추출 복제에서 두 모델을 함께 채점하므로 공통 성분이 상쇄되고,
sd 가 2~3배 좁아진다 (`harness/paired.py`).

## 저장소에 없는 것

| 항목 | 크기 | 받는 법 |
|---|---|---|
| `data_raw/` | 18 GB | HuggingFace `recursionpharma/rxrx3-core` |
| `weights/` | 1.3 GB | 아래 참조 |
| `out/*.parquet` | 3.5 GB | 재생성 가능 (`scripts/`) |
| `dinov2/` | — | `git clone https://github.com/facebookresearch/dinov2` (`7764ea0`) |
| `EFAAR_benchmarking/` | — | `git clone https://github.com/recursionpharma/EFAAR_benchmarking` (`2935f21`) |

**가중치는 재배포하지 않는다.** DINO-BoC 체크포인트
(`channel_adaptive_dino_vitl16_pretrain_cells-ef7c17ff.pth`) 는 Meta 의 비상업
라이선스로, OpenPhenom-S/16 은 Non-Commercial EULA 로 받은 것이다. 각자 원본
배포처에서 동의하고 받아야 한다.

## 재현 절차

```bash
# 0. 환경 (Python 3.11, torch 2.6.0+cu124, CUDA)
pip install -r requirements.txt

# 1. 하네스가 공개 임베딩을 재현하는지 먼저 확인한다 (게이트)
python -m harness.run gates --only g1

# 2. DINO-BoC 추론 — 222,601 웰, RTX 2080 SUPER 기준 약 6.3시간
python -m harness.infer_boc

# 3. 차원 통제 arm
python -m harness.make_pca384

# 4. 유전자-유전자
python -m harness.run bench --emb <parquet> --name <라벨> --align tvn
python -m harness.paired

# 5. 화합물-유전자 — 설정당 약 40~50분
python -m harness.dti --emb <parquet> --name <라벨> --align tvn --seeds 100
python -m harness.dti_paired --a "DINO-BoC" --b "OpenPhenom-S/16"

# 6. 표와 그림
python -m harness.make_tables
python -m harness.make_figures
```

`infer_boc.py` 와 `dti.py` 는 체크포인트를 남긴다. 중간에 죽어도 이어서 돌면
된다 (첫 추론이 64,700/222,601 에서 죽어 2시간을 날린 뒤에 넣은 장치다).

## 알려진 사실

**논문 수치가 그대로 재현되지 않는다.** 공개된 OpenPhenom 임베딩에 레퍼런스
노트북 절차를 그대로 적용하면 `.326/.388/.170/.297` 이 나오는데 논문 표는
`.300/.352/.158/.281` 이다. 관계 쌍 개수는 정확히 일치한다(1209/958/569/495/1737).
그래서 G1 게이트는 논문 값이 아니라 **직접 측정한 값**을 기준으로 잠근다.

EFAAR 코드에서 확인한 함정 3개(raise 없는 ValueError, 노트북의 inner merge 가
웰을 조용히 버리는 문제, 결정론적 null)는 REFERENCE.md 에 적어두었다.

## 라이선스

이 저장소의 코드(`harness/`, `scripts/`)는 자유롭게 써도 된다. 평가 코드
(EFAAR_benchmarking, Apache-2.0)와 모델 가중치는 각자의 라이선스를 따른다.
