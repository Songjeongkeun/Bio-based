# 고정된 채점 하네스

DINO-BoC vs OpenPhenom-S/16 비교를 위한 채점대. **한 번 고정했으면 비교 실험이
끝날 때까지 `config.py`를 건드리지 않는다.** 모델마다 다른 것은 넘겨주는
임베딩 parquet 하나뿐이다.

측정일 2026-12-30 · EFAAR_benchmarking trunk `2935f21` · Python 3.11

---

## 쓰는 법

```powershell
.venv\Scripts\python.exe -m harness.run gates
.venv\Scripts\python.exe -m harness.run score --emb data_raw\DINOBoC_rxrx3_core_embeddings.parquet --name DINO-BoC --bootstrap
```

결과는 `results/results.csv`에 누적된다. 모델명·설정·차원·EFAAR 커밋·시각이
같이 기록되므로 비교표의 모든 행을 역추적할 수 있다.

설계 축 하나를 움직일 때:

```powershell
.venv\Scripts\python.exe -m harness.run score --emb ... --name DINO-BoC --align tvn --label "tvn"
```

`--align {pcacs,tvn,centerscale,none}` · `--agg {mean,median,2step}`.
**기본값(`pcacs` + `mean`)이 primary이고, 나머지는 전부 실험 arm이다.**
비교표에서 설정을 명시하지 않은 행은 primary로 간주한다.

---

## 임베딩 계약

모델이 내놓는 산출물은 parquet 하나뿐이다.

| 항목 | 값 |
| --- | --- |
| 스키마 | `well_id` + `feature_0 … feature_{d-1}` |
| 행 수 | **222,601** — 하나라도 빠지면 거부 |
| 중복 | `well_id` 중복 거부 |
| 값 | 유한값만 (NaN/inf 거부) |
| 내용 | **인코더 원출력.** PCA·센터링·표준화·집계 전부 금지 |

차원 `d`는 자유다. PCA-CS는 차원을 줄이지 않으므로(`PCA()`를
`n_components` 없이 대조군에 적합) 384든 1024든 그대로 통과한다. 단
**`d`가 대조군 웰 수(35,546)를 넘으면 조용히 줄어든다.**

`contract.py`가 이걸 전부 검사하고 어기면 `ContractError`를 던진다. EFAAR 자체
가드는 작동하지 않기 때문이다 — 아래 "함정" 참조.

---

## 검증 게이트

두 게이트가 모두 통과해야 어떤 모델의 숫자도 믿을 수 있다.

### G0 — 랜덤 벡터

랜덤 가우시안 384차원을 실제 파이프라인에 그대로 통과시킨다. 시드 5개.

| source | mean | std | min | max |
| --- | --- | --- | --- | --- |
| CORUM | 0.103 | 0.016 | 0.076 | 0.117 |
| hu.MAP | 0.100 | 0.014 | 0.081 | 0.121 |
| Reactome | 0.098 | 0.008 | 0.088 | 0.109 |
| SIGNOR | 0.107 | 0.019 | 0.095 | **0.139** |
| StringDB | 0.099 | 0.007 | 0.091 | 0.110 |

시드 평균이 0.10 ± 0.02 안에 들어오면 통과. **개별 값이 아니라 평균으로
판정한다.** recall은 해당 source의 관계 개수에 대한 비율이고(SIGNOR 495,
Reactome 569), 관계들이 유전자를 공유해 독립이 아니라서 한 번의 실행은 크게
흔들린다.

> **이 흔들림 자체가 벤치마크의 잡음 바닥이다.** SIGNOR는 순수 잡음으로
> 0.095~0.139를 오간다. **SIGNOR·Reactome에서 0.04 미만의 차이는 아무것도
> 말해주지 않는다.** 비교표를 읽을 때 이 사실을 먼저 적을 것.

### G1 — 공개 OpenPhenom 임베딩

공개된 `OpenPhenom_rxrx3_core_embeddings.parquet`으로 아래 값이 나와야 한다.

| source | 기준값 | 논문 Table 6 | 차이 |
| --- | --- | --- | --- |
| CORUM | **0.325889** | 0.300 | +0.026 |
| hu.MAP | **0.388309** | 0.352 | +0.036 |
| Reactome | **0.170475** | 0.158 | +0.012 |
| SIGNOR | **0.155556** | (표에 없음) | — |
| StringDB | **0.297064** | 0.281 | +0.016 |

허용 오차 0.002 — recall은 결정적이라 BLAS 수치 차이만 흡수하면 된다.

### 논문 수치는 재현되지 않는다

**G1의 기준은 논문이 아니라 위 측정값이다.** 공개 노트북을 그대로 따라도 논문
Table 6의 OpenPhenom 행은 나오지 않는다. 네 DB 모두 일관되게 높다.

관계 개수는 논문과 정확히 일치한다 — CORUM 1,209 / hu.MAP 958 /
Reactome 569 / StringDB 1,737. 즉 유전자 집합(736)과 DB 필터링은 동일하고,
차이는 정렬·집계 단계에서 생긴다. 변형 네 가지를 시도했으나 논문 값에
도달하는 조합은 없었다.

| 변형 | CORUM | hu.MAP | Reactome | StringDB | 평균 편차 |
| --- | --- | --- | --- | --- | --- |
| 논문 | .300 | .352 | .158 | .281 | — |
| **A 노트북 그대로 (primary)** | **.326** | **.388** | **.170** | **.297** | .023 |
| B CRISPR 웰만으로 PCA-CS 적합 | .333 | .394 | .169 | .297 | .025 |
| C 2단계 집계 | .325 | .377 | .163 | .289 | .016 |
| D 1단계 중앙값 | .337 | .398 | .158 | .308 | .027 |

참고로 편차 +0.026은 유전자 부분추출 sd(CORUM 0.024)와 비슷한 크기다.

**보고서에 쓸 것:** 공개 코드와 공개 임베딩으로 논문 Table 6이 재현되지 않으며,
편차는 네 DB에서 +0.012~+0.036의 일관된 양의 방향이다.

---

## 고정된 설정

`rxrx3_core_benchmarks_openphenom.ipynb`를 읽어 확정한 값이다. 논문 본문이
아니라 **코드**가 근거다.

| 요소 | 값 | 비고 |
| --- | --- | --- |
| 보정 | `pca_centerscale_on_controls` | TVN은 full RxRx3용 |
| 배치 | `experiment_name` (180개) | plate 아님 |
| 대조군 | `EMPTY_control` | |
| 집계 | 1단계 mean | 가이드 단계 없음 |
| perturbation 열 | `treatment.split("_")[0]` | `CENPC_guide_3` → `CENPC` |
| 유전자 맵 | **736행** | 735 유전자 + `EMPTY_control` |
| DB | 5종 계산, 논문 4종을 primary로 보고 | SIGNOR는 논문 표에 없음 |
| 임계값 | `recall_0.05_0.95` | |

몇 가지 더:

- PCA-CS는 **화합물 웰까지 포함한 전체**에 적합하고, 유전자-유전자 채점 직전에
  `perturbation_type == 'CRISPR'`로 거른다.
- `EMPTY_control`은 유전자 맵에 엔티티로 들어간다. 어느 DB에도 없으니 관계
  개수에는 영향이 없고 **null 분포에만** 735쌍 섞인다.
- 메타데이터 농도는 12종이지만 `COMPOUND_CONCENTRATIONS`(8종) 필터가
  `0.002 / 0.026 / 0.26 / 2.6`을 걸러낸다.

---

## 오차 막대

`known_relationship_benchmark`는 **완전히 결정적이다.** null은 맵 전체 쌍별
코사인 유사도 전부 — C(736,2) = 270,480개 — 이고 샘플링이 아니다.
`constants.N_NULL_SAMPLES = 5000`은 이 코드 경로에서 **쓰이지 않는다.**
`RANDOM_SEED`를 바꿔도 recall은 한 자리도 안 움직인다.

따라서 논문의 "null 3시드 평균, σ ≤ 0.001"은 이 코드로 만들 수 없는 숫자다.
비교표에 그걸 쓰면 안 된다.

대신 `bootstrap.py`가 **유전자 집합을 80%씩 100번 부분추출**해 분산을 잰다.
복원추출은 쓰지 않는다 — 중복된 유전자가 코사인 유사도 1.0 쌍을 null에 넣어
임계값을 부풀린다.

OpenPhenom primary 기준 실측:

| source | recall | sd | 2.5–97.5% |
| --- | --- | --- | --- |
| CORUM | 0.326 | 0.024 | 0.285–0.375 |
| hu.MAP | 0.388 | 0.028 | 0.336–0.445 |
| Reactome | 0.170 | 0.017 | 0.140–0.200 |
| SIGNOR | 0.156 | 0.022 | 0.107–0.187 |
| StringDB | 0.297 | 0.018 | 0.258–0.323 |

> 이건 **표집 신뢰구간이 아니라 유전자 집합 교란에 대한 안정성 추정치다.**
> 보고서에 그렇게 적을 것. 실험 단위 부트스트랩(배치 분산까지 포함)은 복제마다
> 정렬을 다시 돌려야 해서 지금은 넣지 않았다.

**이 sd가 주장 가능한 차이의 하한선이다.** CORUM에서 0.024보다 작은 격차는
주장하지 말 것.

---

## DINO-BoC 추론 (`infer_boc.py`)

가중치가 오기 전에 경로를 전부 검증해 뒀다. `--random-init`은 학습 안 된
가중치로 파이프라인만 돌려본다 — **점수로 쓰면 안 된다.**

```powershell
# 경로 검증
.venv\Scripts\python.exe -m harness.infer_boc --random-init --limit 64 --out data_raw\_smoke.parquet
# 처리량 측정 + 전체 추산
.venv\Scripts\python.exe -m harness.infer_boc --random-init --estimate
# 실제 실행 (약 7.5시간, RTX 2080 SUPER)
.venv\Scripts\python.exe -m harness.infer_boc --weights-path weights\channel_adaptive_dino_vitl16_pretrain_cells-ef7c17ff.pth --out data_raw\DINOBoC_rxrx3_core_embeddings.parquet
```

`python -I`로 실행하면 안 된다 — `-I`가 cwd를 `sys.path`에서 빼서
`harness` 패키지를 못 찾는다.

`dinov2` 클론은 `rxrx3_1ch/dinov2`에 있다. 모델은 302.8M 파라미터
(OpenPhenom ViT-S 인코더 약 25M의 약 12배 — 25M은 HuggingFace 모델 카드 기준).

### 체크포인트 — 중단되면 이어서 돈다

2026-12-30에 전체 실행이 64,700웰(29%)에서 죽어 약 2시간치를 통째로 날렸다.
당시 코드는 메모리에 다 쌓았다가 끝에 `to_parquet`를 한 번만 불렀기 때문에
중간 결과가 전혀 없었다. 그래서 shard 방식을 넣었다.

- `--checkpoint-every` (기본 10,000웰)마다 `part-NNNNN.parquet`을 떨군다.
  죽어도 손실은 **최대 10,000웰 ≈ 18분**이다.
- 기본 위치는 `<out>.shards/`. `--checkpoint-dir`로 바꾼다.
- **같은 명령을 그대로 다시 실행하면 재개된다.** 이미 끝난 `well_id`는
  JP2 디코딩 **전에** 걸러지므로, 재개 비용은 shard의 `well_id` 컬럼을 읽는
  것뿐이다.
- 끝나면 shard들을 합쳐 최종 parquet을 쓴다. shard 디렉터리는 남으니
  성공 후 지우면 된다.
- `--checkpoint-every 0`이면 예전처럼 메모리에만 쌓는다(스모크 테스트용).

**검증한 것** — 재개한 결과가 한 번에 돌린 결과와 **비트 단위로 동일**하고
웰 순서도 같다(40웰, 20+20 재개 대조). shard 쓰기는 임시 이름 후 `replace`라
쓰다 죽어도 잘린 파일을 신뢰하지 않는다.

**설정이 다르면 재개를 거부한다.** `run.json`에 arch·weights 파일명·
`n_params`·crop·size·n_blocks·pool·avgpool을 적어두고 대조한다. 어긋나면
무엇이 달라졌는지 출력하고 종료 코드 1로 죽는다 — 출력 파일도 안 만들고
체크포인트도 안 건드린다. 설정이 섞인 shard는 둘 중 어느 것도 아닌 parquet을
조용히 만들어낸다. 서명 URL의 쿼리스트링은 요청마다 바뀌므로 가중치는
**파일명만** 비교한다.

### 기본값의 근거

| 플래그 | 기본 | 왜 |
| --- | --- | --- |
| `--n-blocks` | **1** | 논문 평가는 마지막 4블록. 채널 평균 후 4×1024 = 4,096으로 상한 초과이고, **튜닝된 설정**이라 OpenPhenom에 평범한 최종층을 주면서 BoC만 튜닝하면 편향. 4는 별도 arm으로 |
| `--pool` | **channel_mean** | `get_intermediate_layers`의 CLS는 `(B, C*D)` — 채널 순서대로 이어붙음. 채널 축 평균이 고정 길이와 순서 불변을 동시에 해결 |
| `--crop` | **tile4** | 논문이 OpenPhenom에 쓴 것 — 512를 256 타일 4장, 임베딩 평균 |
| `--size` | 224 | BoC 사전학습 해상도 |

`--pool cls_concat --n-blocks 4`는 **24,576차원**이 나온다(실측). 스크립트가
상한 초과를 경고한다.

### 측정된 비용 (RTX 2080 SUPER, fp16, 600웰 정상상태)

| workers | batch-wells | wells/s | 전체 222,601웰 |
| --- | --- | --- | --- |
| 0 (순차 디코딩) | 4 | 6.63 | 9.3 h |
| **8 (기본)** | **4** | **8.23** | **7.5 h** |
| 8 | 8 | 8.22 | 7.5 h |
| 12 | 8 | 8.04 | 7.7 h |

전체 forward 횟수는 `tile4` 기준 **5,342,424회** (6채널 × 4뷰 × 222,601웰).
채널마다 별도 forward이므로 OpenPhenom ViT-S 대비 연산이 수십 배다 — (B)의
효율성 분석에 그대로 들어간다.

### 디코딩 병렬화에서 실제로 얻은 것

`imagecodecs`가 GIL을 풀기 때문에 스레드로 충분하다(480장 기준 1스레드
246 img/s → 8스레드 1329 img/s, 5.4배). 프로세스 풀과 blob 피클링은 불필요하다.

**얻은 것은 24%지 2배가 아니다.** 9.3 h → 7.5 h. 디코딩 25 ms/웰이 완전히
숨겨졌고(순차 151 ms/웰에서 25를 빼면 126 ms/웰 = 7.9 wells/s, 실측 8.23),
그래서 **이제는 GPU 바운드다.** workers를 더 늘려도, 배치를 키워도 움직이지
않는 이유다.

더 줄이려면 GPU 쪽을 건드려야 한다. 가장 유력한 것은 xFormers다 — 지금
`xFormers is not available` 경고가 뜨고 dinov2의 attention이 수동 경로로
떨어진다. 다만 Windows + cu124 설치가 까다롭다. 7.5 h면 하룻밤이라 그대로 둔다.

### 재현성

`--random-init`은 호출마다 다른 난수 가중치를 뽑으므로, 두 실행을 비교하려면
`--seed`를 고정해야 한다. 같은 시드에서 `--workers 0`과 `--workers 8`의
임베딩은 **비트 단위로 동일**함을 확인했다.

---

## 결과 — DINO-BoC vs OpenPhenom-S/16

측정일 2026-12-31, EFAAR `2935f21`, 전 설정 222,601웰 전수.
`results/results.csv`에 6개 설정 × 5개 DB = 30행.

`recall_0.05_0.95` (괄호는 유전자 80% 재표집 100회의 **주변** sd):

| DB | OP pcacs | BoC-384 pcacs | BoC-1024 pcacs | OP tvn | BoC-384 tvn | BoC-1024 tvn | 논문 CP |
|---|---|---|---|---|---|---|---|
| CORUM    | .326 (.024) | .334 (.024) | .369 (.025) | .380 (.022) | .404 (.024) | **.425** (.024) | .361 |
| hu.MAP   | .388 (.028) | .410 (.027) | .439 (.027) | .445 (.027) | .480 (.026) | **.503** (.026) | .444 |
| Reactome | **.170** (.017) | .148 (.014) | .155 (.014) | .158 (.016) | .148 (.014) | .155 (.014) | .160 |
| SIGNOR   | **.156** (.022) | .135 (.017) | .141 (.018) | .145 (.021) | .117 (.013) | .115 (.014) | — |
| StringDB | .297 (.018) | .296 (.019) | .325 (.019) | .314 (.018) | .341 (.019) | **.355** (.019) | .330 |

읽는 법:

1. **BoC-1024 + TVN이 최고 설정.** 주요 3개 DB에서 OpenPhenom+TVN 대비
   CORUM +.045, hu.MAP +.058, StringDB +.041. 논문의 CellProfiler 기준선도
   셋 다 넘는다.
2. **Reactome과 SIGNOR는 BoC가 더 낫지 않다.** Reactome은 사실상 무승부,
   SIGNOR는 TVN에서 .115까지 내려가 OpenPhenom(.145)에 진다. 보고서에
   "전면적 우위"로 쓰면 안 된다. (CORUM·hu.MAP은 물리적 복합체,
   Reactome·SIGNOR는 경로/신호 관계라는 차이가 있지만, 이건 가설이지
   측정된 사실이 아니다.)
3. **이득은 모델과 차원이 반반.** TVN 기준 384차원에서의 모델 효과가
   CORUM +.024 / hu.MAP +.035 / StringDB +.027, 거기서 1024차원으로 늘린
   효과가 +.021 / +.023 / +.014. 1024는 과제 상한 2,048 안이라 그대로 써도
   되지만 두 축을 분리해서 보고할 것.
4. **pcacs만 보면 결론이 뒤집힌다.** 384차원 pcacs에서는 모델 효과가
   +.008 / +.022 / −.001로 주변 sd 안쪽이다. 정렬 방식을 하나만 보고
   "같은 차원이면 구분되지 않는다"고 쓰면 틀린다.
5. **파이프라인은 결정적이다.** OpenPhenom tvn을 부트스트랩 없이/있이 두 번
   돌린 점추정값이 `max |차이| = 0.0`으로 완전히 일치했다.
   (`results/results.csv.bak`에 중복 제거 전 35행 보관.)

### 주변 sd로는 두 모델을 비교할 수 없다 (`paired.py`)

위 표의 sd는 **한 모델의** 유전자 재표집 변동폭이다. 두 모델의 격차를
그 sd와 견주는 것은 틀렸고, 틀린 방향도 보수적인 쪽이다 — 두 모델은 동일한
유전자 맵으로 채점되므로 어쩌다 쉬운 부분집합은 양쪽 모두에게 쉽고, 그 공통
성분은 차이를 구할 때 상쇄되는데 주변 sd는 그대로 안고 간다.

`bootstrap.subsample_recall`은 `default_rng(BOOTSTRAP_SEED)`로 부분집합을
뽑고, 두 모델의 유전자 맵은 같은 736개가 같은 순서로 들어 있다. 따라서
복제 *i*는 양쪽에서 **문자 그대로 같은 유전자 집합**이고, 복제별 recall은
이미 짝지어져 있다. 올바른 통계는 차이의 분산이다.

```
python -m harness.paired --align tvn \
  --a-emb data_raw/DINOBoC_rxrx3_core_embeddings.parquet --a-name "DINO-BoC" \
  --b-emb data_raw/OpenPhenom_rxrx3_core_embeddings.parquet --b-name "OpenPhenom-S/16" \
  --csv results/paired/tvn_boc1024_vs_openphenom.csv
```

유전자 순서가 다르면 거부한다 — 그 경우 짝짓기는 무의미하고, 거기서 나온
더 좁은 구간은 사실이 아니다. 복제별 recall은 `results/boot/`에 캐시한다
(TVN-1024 정렬 한 번이 10분을 넘는다).

#### 측정 결과 (100 복제, 유전자 80%)

`delta` = A − B, `sd_p` = **짝지은 차이의** sd, `win` = A가 이긴 복제 수.
괄호 안은 같은 칸의 주변 sd — 짝지으면 2~3배 좁아진다.

**① TVN, BoC-1024 vs OpenPhenom** (`results/paired/tvn_boc1024_vs_openphenom.csv`)

| DB | BoC | OP | delta | sd_p (주변) | Δ/sd | win |
|---|---|---|---|---|---|---|
| CORUM    | .425 | .380 | **+.045** | .008 (.024/.022) | 5.6 | 100/100 |
| hu.MAP   | .503 | .445 | **+.058** | .010 (.026/.027) | 6.0 | 100/100 |
| Reactome | .155 | .158 | −.004 | .011 (.014/.016) | −0.3 | 28/100 |
| SIGNOR   | .115 | .145 | **−.030** | .013 (.014/.021) | −2.3 | 1/100 |
| StringDB | .355 | .314 | **+.041** | .007 (.019/.018) | 5.7 | 100/100 |

**② TVN, BoC-384 vs OpenPhenom — 동일 차원** (`tvn_boc384_vs_openphenom.csv`)

| DB | BoC-384 | OP | delta | sd_p | Δ/sd | win |
|---|---|---|---|---|---|---|
| CORUM    | .404 | .380 | **+.023** | .008 | 3.1 | 100/100 |
| hu.MAP   | .480 | .445 | **+.035** | .011 | 3.1 | 100/100 |
| Reactome | .148 | .158 | −.011 | .013 | −0.8 | 15/100 |
| SIGNOR   | .117 | .145 | **−.028** | .013 | −2.2 | 1/100 |
| StringDB | .341 | .314 | **+.027** | .008 | 3.6 | 100/100 |

**③ pcacs, BoC-384 vs OpenPhenom** (`pcacs_boc384_vs_openphenom.csv`)

| DB | BoC-384 | OP | delta | sd_p | Δ/sd | win |
|---|---|---|---|---|---|---|
| CORUM    | .334 | .326 | +.008 | .007 | 1.1 | 90/100 |
| hu.MAP   | .410 | .388 | **+.022** | .009 | 2.4 | 100/100 |
| Reactome | .148 | .170 | **−.023** | .011 | −2.1 | 1/100 |
| SIGNOR   | .135 | .156 | −.020 | .011 | −1.8 | 5/100 |
| StringDB | .296 | .297 | −.001 | .006 | −0.1 | 53/100 |

**④ TVN, BoC-1024 vs BoC-384 — 차원만 바뀐 축** (`tvn_boc1024_vs_boc384.csv`)

| DB | 1024 | 384 | delta | sd_p | Δ/sd | win |
|---|---|---|---|---|---|---|
| CORUM    | .425 | .404 | **+.022** | .006 | 3.3 | 100/100 |
| hu.MAP   | .503 | .480 | **+.023** | .009 | 2.7 | 99/100 |
| Reactome | .155 | .148 | +.007 | .010 | 0.7 | 72/100 |
| SIGNOR   | .115 | .117 | −.002 | .009 | −0.2 | 39/100 |
| StringDB | .355 | .341 | **+.014** | .006 | 2.6 | 99/100 |

#### 분해 (TVN, 전부 짝지은 값)

| DB | 모델 효과 (②) | 차원 효과 (④) | 합 (①) |
|---|---|---|---|
| CORUM    | +.023 | +.022 | +.045 |
| hu.MAP   | +.035 | +.023 | +.058 |
| StringDB | +.027 | +.014 | +.041 |
| Reactome | −.011 | +.007 | −.004 |
| SIGNOR   | **−.028** | −.002 | −.030 |

- CORUM은 모델과 차원이 거의 반반, hu.MAP·StringDB는 모델 쪽이 더 크다.
- **SIGNOR의 패배는 전적으로 모델 효과다** — 차원을 늘려도 회복되지 않는다
  (−.002, 39/100). 즉 "차원을 줄였더니 진다"가 아니라 BoC 표현 자체가
  SIGNOR 관계에서 OpenPhenom보다 약하다.
- 정렬을 pcacs로 바꾸면(③) **동일 차원에서의** 모델 효과가 CORUM +.008(1.1σ),
  StringDB −.001로 무너진다. 다만 1024차원에서는 pcacs에서도 이긴다(아래 격자).
  즉 **동일 차원 모델 효과는 정렬에 의존하고, 1024+BoC 조합의 우위는 정렬에
  강건하다.** 정렬 하나만 보고 "모델이 낫다/아니다"를 쓰면 틀린다.

#### 정렬 × 차원 격자 — BoC − OpenPhenom (괄호는 100복제 중 이긴 횟수)

| DB | pcacs·384 | pcacs·1024 | tvn·384 | tvn·1024 |
|---|---|---|---|---|
| CORUM    | +.008 (90) | **+.043** (100) | **+.023** (100) | **+.045** (100) |
| hu.MAP   | **+.022** (100) | **+.051** (100) | **+.035** (100) | **+.058** (100) |
| Reactome | −.023 (1) | −.016 (4) | −.011 (15) | −.004 (28) |
| SIGNOR   | −.020 (5) | −.014 (13) | **−.028** (1) | **−.030** (1) |
| StringDB | −.001 (53) | **+.028** (100) | **+.027** (100) | **+.041** (100) |

네 칸에서 일관된 것은 두 가지뿐이다. **hu.MAP은 어떤 설정에서도 BoC가
100/100으로 이기고, Reactome은 어떤 설정에서도 BoC가 이기지 못한다.**
나머지는 설정에 따라 움직인다 — CORUM과 StringDB의 우위는 차원이 1024이거나
정렬이 TVN일 때만 분명하고, SIGNOR의 패배는 TVN이 오히려 키운다
(pcacs −.014 → tvn −.030).

### 그림 (`make_figures.py`)

```
python -m harness.make_figures      # results/figures/*.png, 200 dpi
```

| 파일 | 내용 |
|---|---|
| `results/figures/fig1_recall.png` | 절대 재현율 점도표, pcacs/TVN 2면. 세 계열(OpenPhenom·BoC-384·BoC-1024)과 논문 CellProfiler 기준선 |
| `results/figures/fig2_delta.png` | 짝지은 격차, 정렬 × 차원 4면. ±1 짝지은 sd, 진한 색 = 100복제 중 95회 이상 한 방향 |

숫자는 전부 `results/`에서 읽는다 — 그림에 직접 적어 넣지 않는다. 표와
어긋나는 그림은 없는 것만 못하다. 행 순서는 TVN·1024 격차 내림차순
(hu.MAP, CORUM, StringDB, Reactome, SIGNOR)으로 두 그림이 같다.

`draw_table(..., groups=[(라벨, 시작열, 끝열), ...])`은 열 묶음 위에 모델 이름을
얹는다. `tbl5`처럼 한 표에 두 비교가 들어가면 본문만 봐서는 어느 쪽이 어느
모델인지 알 수 없고, 각주는 열 라벨을 대신하지 못한다.

### 차원 통제 arm (`make_pca384.py`)

```
python -m harness.make_pca384 --check    # 재사영해 기존 파일과 비교, 쓰기 없음
python -m harness.make_pca384            # 새로 쓴다
```

BoC는 1024차원, OpenPhenom은 384차원이라 **이긴 이유가 모델인지 길이인지**
가려지지 않는다. 같은 임베딩을 384차원으로 사영해 별도 행으로 채점해야
차원 축이 고정된다.

세 가지를 지킨다:

1. **PCA를 전체 웰에 적합한다 — 배치별 통계를 일절 쓰지 않는다.** 이 사영은
   인코더 출력단의 일부지 정렬 단계가 아니다. 배치별로 적합했다면 BoC
   쪽에만 배치 보정을 한 번 더 먹인 셈이 되고 비교가 무너진다.
2. **float64 블록 누적** (2만 행). float32로 22만 행을 누적하면 뒤쪽 작은
   고유값이 날아가고, 전체 float64 복사본은 3.6 GB다.
3. **부호 규약** — 성분마다 절대값 최대 로딩을 양수로. LAPACK의 고유벡터
   부호는 임의라, 안 하면 같은 입력에 부호가 뒤집힌 출력이 나올 수 있다.

`eigh` 정확 분해라 **결정론적이고 기록할 시드가 없다.** 입력 parquet도
`load_embeddings`로 검사해, 깨진 1024차원 파일은 여기서 걸린다.

> **통제되지 않는 것:** 파라미터 수. BoC는 ViT-L/16 302.8M, OpenPhenom은
> ViT-S/16 인코더 약 25M(모델 카드 기준)으로 약 12배 차이다. 이 arm은 **출력 길이를 맞춘 비교**이지 동등 조건
> 비교가 아니다. 보고서에 그렇게 쓰면 과장이다.

### 표 이미지 (`make_tables.py`)

```
python -m harness.make_tables      # results/figures/tbl*.png, 200 dpi
```

그림과 같은 숫자를 보고서에 바로 붙일 수 있는 표 형태로 렌더한다.

| 파일 | 내용 |
|---|---|
| `tbl1_recall_tvn.png` | TVN 정렬 절대 재현율. 3계열 + 논문 CellProfiler, 괄호는 부분추출 sd |
| `tbl1_recall_pcacs.png` | 같은 표의 pcacs 정렬 판 |
| `tbl2_paired_tvn1024.png` | 짝지은 격차(BoC-1024 vs OpenPhenom, TVN): 격차 / 짝지은 sd / Δ·sd / 승률 |
| `tbl3_grid.png` | 정렬 × 차원 4칸 격자, 칸마다 격차와 승리 횟수 |
| `tbl4_dti_signal.png` | DTI 신호 존재 검증 — 세 모델의 베이스라인 대비 lift (농도 max) |
| `tbl5_dti_paired.png` | **DTI 본 결과** — 농도를 복제 단위로 본 짝지은 비교, 두 블록 |
| `tbl6_dti_flip.png` | 농도별 부호 뒤집힘 — 시드 sem을 증거로 쓰면 안 되는 이유 |

강조 규칙은 그림과 같다: **승률 95 이상 또는 5 이하만 진한 글씨**,
그 사이는 흐리게 둔다. 색 점은 `tbl2`에만 찍고 칸이 넓은 `tbl3`에서는
생략한다 — 오른쪽 정렬된 숫자 옆에 점을 찍으면 글자 위로 올라온다.

`make_figures.py`와 같은 규칙을 따른다: 숫자는 전부
`results/results.csv`와 `results/paired/*.csv`에서 읽는다.

#### Δ/sd를 읽을 때의 단서

이 sd는 고정된 736개 유전자에서 80%씩 겹쳐가며 뽑은 부분집합의 변동폭이다.
복제들은 독립이 아니고, 모집단에 대한 신뢰구간도 아니다 — `bootstrap.py`
머리말이 말하는 그대로 **안정성 추정치**다. 따라서 5.6σ 같은 숫자를 p-값으로
환산하면 안 된다. 더 정직한 요약은 `win`이다: 100번의 부분집합 중 몇 번
이겼는가. CORUM·hu.MAP·StringDB는 ①②에서 100/100, SIGNOR는 1/100이다.


## 결과 — 화합물-유전자 (DTI)

`python -m harness.dti --emb <parquet> --name <label> --align tvn --seeds 100`
세 설정, 2026-12-31, 총 2시간 6분. 맵은 세 번 모두 14,090행
(COMPOUND 13,354 + CRISPR 736)으로 동일하다. 시드당 비용은 384차원 21.7초,
1024차원 23.1초 — **차원 영향은 1.1배뿐이고, 1024차원의 실제 비용은 정렬이다
(1.5분 → 11.8분)**.

### 두 모델 다 DTI 신호는 있다

자기 셔플 베이스라인 대비 (농도 `max`):

| 모델 | mean_AP | 베이스라인 | lift | lift/sem |
|---|---|---|---|---|
| OpenPhenom-S/16 | .2703 | .2219 | +.0484 | 24.9 |
| DINO-BoC (384) | .2718 | .2219 | +.0498 | 28.5 |
| DINO-BoC (1024) | .2751 | .2219 | +.0531 | 30.1 |

AUROC도 셋 다 0.53~0.55로 무작위 0.50 위다. **벤치마크는 작동한다.**

### 그런데 모델 사이는 갈리지 않는다

농도를 복제 단위로 본 짝지은 비교 (`dti_paired.py`):

| 비교 | 지표 | 평균 차이 | 차이/sem | BoC 우세 농도 |
|---|---|---|---|---|
| BoC-1024 vs OP | mean_AP | +.0012 | 0.36 | 4/9 |
| | mean_AUROC | +.0013 | 0.50 | 4/9 |
| | median_AP | −.0027 | −0.69 | 3/9 |
| | upper_quantile_AP | +.0053 | 1.02 | 4/9 |
| BoC-384 vs OP | mean_AP | −.0007 | −0.17 | 4/9 |
| | mean_AUROC | −.0029 | −0.55 | 4/9 |
| BoC-1024 vs BoC-384 | mean_AUROC | +.0042 | 1.15 | 7/9 |

**어느 칸도 |차이/sem| 1.3을 넘지 않는다.** 9개 농도 중 3~4개만 BoC 쪽이다.
유전자-유전자에서 CORUM·hu.MAP·StringDB를 100/100으로 이기던 것과 대조된다.

> **결론: DTI 축에서 파라미터 12배는 보이지 않는다.**

### 시드 sem을 증거로 쓰면 안 되는 이유 — 이 데이터가 보여준다

같은 BoC-1024 vs OpenPhenom, 같은 mean_AP인데 농도별 시드 sem 기준으로는:

| 농도 | 차이 | 차이/sem(시드) | win |
|---|---|---|---|
| 0.025 | +.0210 | **+32.5** | 100/100 |
| 0.25 | +.0115 | +20.0 | 97/100 |
| 2.5 | −.0083 | −11.5 | 15/100 |
| 10.0 | −.0083 | **−12.1** | 14/100 |

**32σ와 −12σ가 같은 모델 쌍에서 나온다.** 시드는 임베딩과 맵을 고정한 채
샘플링만 흔들므로 sem이 비현실적으로 좁다. 용량 하나만 바뀌어도 부호가
뒤집히는 차이에 30σ를 붙이는 건 숫자의 오용이다. 보고서에는 **농도 단위
요약**을 쓰고, 시드 sem은 "재현성"으로만 언급한다.

(농도들도 서로 독립이 아니다 — 대체로 같은 화합물의 다른 용량이다. 그래서
농도 단위 숫자도 검정이 아니라 **일관성 점검**이다.)

### 산출물

| 경로 | 내용 |
|---|---|
| `results/dti/<tag>_seeds.parquet` | 시드 100개 원시 결과 |
| `results/dti/<tag>_summary.csv` | 농도 × 지표, 점수/베이스라인/lift |
| `results/dti/<tag>.json` | 실행 사이드카 (맵 크기, 차원, 소요 시간, 수치 경고) |
| `results/dti/paired/*.csv` | 농도별 짝지은 차이 |
| `results/dti/paired/*_byconc.csv` | 농도 단위 요약 — **보고용은 이것** |


## 함정

### ① EFAAR의 가드가 작동하지 않는다

`benchmarking.py`의 `known_relationship_benchmark` 안:

```python
if not len(features) == len(set(features.index)):
    ValueError("Duplicate perturbation labels in the map.")   # raise 없음
```

예외 객체를 만들고 버린다. **집계를 빼먹고 웰 단위로 넣어도 조용히 숫자가
나온다.** `pipeline._assert_map_valid`가 이걸 대신 검사한다.

### ② 노트북 병합이 inner join

`md.merge(emb.groupby("well_id").mean(), ...)` — 임베딩에 없는 웰은 경고 없이
사라지고, `groupby.mean()`이 중복 웰도 조용히 합친다. `contract.merge`는
`how="left"` 후 결측을 거부하고, `load_embeddings`는 중복을 거부한다.

### ③ TVN이 수치적으로 불안정

`tvn_on_controls`는 `fractional_matrix_power`에서
`ComplexWarning: Casting complex values to real discards the imaginary part`를
띄운다. 배치 공분산이 양정부호가 아니라 복소수 거듭제곱근이 나오고 허수부를
버린다. `pipeline.align`이 이 경고를 잡아 결과에 기록한다.

그런데 **TVN이 PCA-CS보다 훨씬 잘 나온다.** 같은 임베딩에 보정만 바꿔서:

| | CORUM | hu.MAP | Reactome | StringDB |
| --- | --- | --- | --- | --- |
| OpenPhenom + PCA-CS | .326 | .388 | .170 | .297 |
| OpenPhenom + TVN | **.380** | **.445** | .158 | .314 |
| CellProfiler (논문) | .361 | .444 | .160 | .330 |

CORUM +0.054는 부트스트랩 sd의 2.3배다. 모델을 안 바꾸고 보정만 바꿔서
CellProfiler를 CORUM에서 역전한다. "core에서 CellProfiler가 OpenPhenom을
이긴다"는 논문이 고른 정렬 방식의 결과다.

---

## 다음에 할 것

- [x] **DINO-BoC 가중치 확보 완료** (2026-12-30) — 공개 CDN에 없다. 양식
      (https://ai.meta.com/resources/models-and-libraries/cell-dino-downloads/)
      을 내면 서명된 URL 목록이 메일로 온다. 라이선스 동의가 필요하므로 본인이
      직접 내야 한다. 승인 메일에는 체크포인트 5개가 오는데, BoC는 그중 하나다:

      | 파일 | 정체 |
      | --- | --- |
      | **`channel_adaptive_dino_vitl16_pretrain_cells-ef7c17ff.pth`** | **← BoC.** ViT-L/16, ExtendedCHAMMI |
      | `cell_dino_vits8_pretrain_cp-37d20e9c.pth` | Cell-DINO ViT-S/8, Cell Painting, in_chans=5 |
      | `cell_dino_vitl16_pretrain_hpa_sc-d3ab8938.pth` | Cell-DINO ViT-L/16, HPA 단일세포, in_chans=4 |
      | `cell_dino_vitl16_pretrain_hpa_fov-3505c6c0.pth` | Cell-DINO ViT-L/16, HPA FOV, in_chans=4 |
      | `cell_dino_vitl14_pretrain_hpa_fov_highres-f57e7934.pth` | Cell-DINO ViT-L/14, HPA FOV 고해상도 |

      아래 넷은 채널 적응형이 **아니다**(`channel_adaptive=False`). `_cells`가
      ExtendedCHAMMI를 가리킨다.

      **ViT-S/8은 차원 맞춤 대조군으로 바로 쓸 수 없다.** 받아서 검증해 보니
      (`weights/cell_dino_vits8_pretrain_cp-37d20e9c.pth`, 86,164,384바이트,
      텐서 175개 / 21,526,272 파라미터, 키·shape 일치)
      `patch_embed.proj.weight = (384, 5, 8, 8)`, `pos_embed = (1, 257, 384)`.
      즉 **5채널을 한 번에 받고** 입력이 128×128이다. RxRx3-core는 6채널이라
      채널 수가 맞지 않고, 채널 적응형이 아니라서 한 채널씩 넣을 수도 없다
      (필터 5개가 특정 채널·순서에 묶여 있다). 쓰려면 둘 중 하나가 필요하다:
      6채널 중 5개를 버리는 대응표를 정하거나, patch_embed 필터를 평균내
      1채널로 개조하는 것 — 후자는 사전학습 가중치를 손대는 개입이다.

      차원 교란(BoC 1024 vs OpenPhenom 384)을 다루려면 **BoC 임베딩을 PCA로
      384차원으로 줄여 별도 arm으로 채점하는 쪽이 깨끗하다.** 같은 모델·같은
      데이터에 가중치 개조가 없다.

      **서명 URL은 약 2일 만에 만료된다**(정책에 `DateLessThan` epoch). 끊기면
      양식을 재제출해 새 URL을 받는다 — 승인 자체는 유지된다.

      받은 파일: `rxrx3_1ch/weights/`, 1,211,430,072 바이트. 검증 결과
      (`verify_ckpt.py`): 텐서 343개 / 302,827,520 파라미터,
      `patch_embed.proj.weight = (1024, 1, 16, 16)` → embed_dim 1024,
      in_chans 1, patch 16. 아키텍처와 키·shape 완전 일치 → `strict=True` 통과.

      `hubconf`의 로더는 `torch.load(path)`를 `weights_only` 없이 호출하므로,
      새 체크포인트는 먼저 `weights_only=True`로 열어 피클 페이로드가 없음을
      확인할 것.

      학습된 가중치가 실제로 작동하는지 확인하려면 `--random-init`과
      유효 랭크를 비교한다 (96웰 기준): 학습 29.0 / 랜덤 6.8,
      쌍별 코사인 평균 0.918 / 0.986. 랜덤은 표현이 한 방향으로 붕괴한다.

      ```python
      model = torch.hub.load(REPO_DIR, 'channel_adaptive_dino_vitl16',
                             source='local', pretrained_url=CA_URL)  # 또는 pretrained_path=
      ```
      **`model(x)`를 쓰면 안 된다.** `forward_features`는 BoC 분기가 없어서
      `patch_embed`(in_chans=1)에 6채널을 밀어 넣게 된다. BoC 재배열은
      `get_intermediate_layers`에만 구현돼 있다
      (`dinov2/models/vision_transformer.py:310`).

      전처리는 `notebooks/cell_dino/inference.ipynb`의 `self_normalize`와 같아야
      한다 — 이미지·채널별 표준화라 OpenPhenom과 동일하게 맞출 수 있다:
      ```python
      x = x / 255
      x = (x - x.mean((-2,-1), keepdim=True)) / (x.std((-2,-1), unbiased=False, keepdim=True) + 1e-7)
      ```

      출력은 블록마다 `(patch (B,C,N,D), cls (B, C*D))`. **cls는 채널 순서대로
      이어붙여져 있다** — 고정 길이와 순서 불변성을 얻으려면 `(B, C, D)`로
      되돌린 뒤 채널 축으로 평균낼 것.
- [x] **DINO-BoC 임베딩 추출 완료** (2026-12-31 05:39) — 222,601웰, 1024차원,
      22,485.6초 (9.90 웰/초). 계약 검증 통과: 중복 0, 메타데이터와 정확히
      일치(누락 0 / 초과 0), NaN·inf 0, 죽은 차원 0/1024.
- [x] 채널 평균 풀링으로 1024차원 맞추기 (concat은 6,144로 2,048 상한 초과)
- [x] **차원 통제 arm** — 1024차원을 PCA로 384차원까지 줄여 별도 행으로 채점.
      PCA는 전체 웰에 대해 적합(배치별 통계 일절 사용 안 함)하므로 정렬 단계가
      하는 일은 OpenPhenom과 동일하게 유지된다. 상위 384성분이 분산의 97.4%,
      상위 10성분만으로 64.7% — 배치 효과가 앞쪽 성분을 지배한다.
      스크립트: `harness/make_pca384.py`, 산출물
      `data_raw/DINOBoC384_rxrx3_core_embeddings.parquet` + 같은 이름의 `.json`.
      `python -m harness.make_pca384 --check`는 다시 사영해 기존 파일과
      비교만 한다 — 2026-12-31 실행에서 max abs diff 0으로 비트 동일.
- [ ] 실험 단위 부트스트랩 (복제마다 정렬 재실행, 느림)
- [ ] 화합물-유전자 DTI 벤치마크 (`compound_gene_benchmark`, 시드 100개)
