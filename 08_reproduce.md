# 08. Как воспроизвести результаты

## Окружение и данные

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision timm pyyaml scikit-learn pandas matplotlib tqdm scipy
# файл chestmnist_128.npz положить в data/
python -m scripts.make_partitions                       # разбиения по configs/partition.yaml (seed 0–12)
```

Длинные запуски выполнялись в Google Colab, Kaggle с GPU; результаты (`runs/`).

## Конфигурация

`configs/base.yaml`: модель `bit` (предобученная), batch 32, lr 3e-4, путь к данным, раздел `fl` (раунды 10, локальные эпохи 1, терпение 3). `configs/partition.yaml`: сценарии S0–S3, k, seed.

## Основные команды

```bash
# центральное обучение (3 seed)
python -m scripts.central_baseline --seed 0

# Local only
python -m scripts.run_local_only --scenario S3 --k 5 --seed 0

# FedAvg
python -m scripts.run_fl --method fedavg --scenario S3 --k 5 --seed 0 --rounds 10

# FedProx с фиксированным μ
python -m scripts.run_fl --method fedprox --mu 0.0001 --scenario S3 --k 5 --seed 0 --rounds 10 --tag _m0_0001

# адаптивный μ (size), контроли (matched, anti), абляция (excess)
python -m scripts.run_fl --method adaptive --strategy size --mu0 0.0001 --scenario S3 --k 5 --seed 0 --rounds 10 --tag _size_mu0_0001
python -m scripts.run_fl --method adaptive --strategy matched --mu0 0.0001 --scenario S3 --k 5 --seed 0 --rounds 10 --tag _matched_mu0_0001
python -m scripts.run_fl --method adaptive --strategy anti --mu0 0.0001 --scenario S3 --k 5 --seed 0 --rounds 10 --tag _anti_mu0_0001

# веса агрегации ∝ n^0.5 и комбинация
python -m scripts.run_fl --method fedavg --agg_power 0.5 --scenario S3 --k 5 --seed 0 --rounds 10 --tag _aggp0_5
python -m scripts.run_fl --method adaptive --strategy size --mu0 0.0001 --agg_power 0.5 --scenario S3 --k 5 --seed 0 --rounds 10 --tag _size_mu0_0001_aggp0_5

# другая случайность обучения на том же разбиении
python -m scripts.run_fl --method fedavg --scenario S2 --k 5 --seed 0 --train_seed 1
```

Флаг `--debug` запускает минимальную версию (2 раунда, по 200 снимков на клиента) для проверки без GPU.

## Соглашения об именах

Папка запуска: `runs/{метод}_{сценарий}_k{k}_s{seed}{тег}`, например `fedprox_S3_k5_s0_m0_0001`, `adaptive_S3_k5_s1_size_mu0_0001_aggp0_5`, `fedavg_S3_k5_s4_aggp0_5`. Внутри: `rounds.csv`, `clients.csv`, `final.json`. Если `final.json` уже есть, запуск пропускается (нужен отдельный `--tag`, чтобы перезапустить в новой папке).

Теги: `_m0_0001` (FedProx μ = 1e-4), `_size_mu0_0001`, `_matched_mu0_0001`, `_anti_mu0_0001`, `_excess_m0_0004`, `_aggp0_5` (веса √n), `_size_mu0_0001_aggp0_5` (комбинация), `_r20_...` (лимит 20 раундов), `ts1_ts1` (другая случайность обучения).

## Скрипты анализа

| Скрипт | Что делает |
|---|---|
| `scripts/aggregate_results.py` | собирает `final.json` всех запусков в `results/tables/all_runs.csv` (с `rare_auc`) |
| `scripts/export_light.py` | копирует лёгкие файлы запусков (без весов) в `results/runs_light/` для коммита |
| `scripts/compare_methods.py` | парные сравнения методов по разбиениям (среднее, sd, t, p, число побед) |
| `scripts/plot_results.py` | кривые по раундам, μ и drift клиентов, таблица drift, разности по меткам |
| `scripts/plot_controls.py` | столбцы контролей и зависимость от μ на крупнейшем клиенте |
| `scripts/plot_paired.py`, `scripts/plot_final.py` | парные разности и качество по разбиениям |
| `scripts/dominance_analysis.py` | связь выигрыша с долей крупнейшего клиента |
| `scripts/analyze_partition_features.py` | связь качества с признаками разбиения |
| `scripts/per_label_table.py` | AUC по меткам и разности между методами |
| `scripts/plot_partitions.py` | распределения основных меток по клиентам |

## Порядок работ (хронология)

1. Загрузка данных, метрики, центральное обучение. 2. Выбор модели (GroupNorm). 3. Разбиения. 4. Цикл ФО и проверки. 5. Базовые оценки, шум, поиск арены. 6. FedProx, перебор μ. 7. Адаптивный μ: подбор, оценка, контроли. 8. Дополнительные разбиения, горизонт 20 раундов. 9. Веса ∝ √n. 10. Комбинация. 11. Проверка на новых разбиениях (seed 9–12).
