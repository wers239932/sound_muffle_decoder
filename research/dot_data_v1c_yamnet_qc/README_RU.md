# DATA v1c: локальный скрининг FSD CC0 (YAMNet v1)

Это проверка пригодности автоматических подсказок для дальнейшей **человеческой** разметки, а не тест качества Sound Muffle Decoder, не обучение и не новая выгрузка аудио. Только 34 ранее приобретённых CC0 записи, их прежние лицензии/физические ID/разбиения/energy-QC сохранены. Никакого доступа к E6 или новым звукам; записи не передавались стороннему сервису. Не меняли роли источников и не выбирали замены по результатам модели.

## Источник модели и исполнение

- [Официальная документация Google MediaPipe Audio Classifier](https://developers.google.com/edge/mediapipe/solutions/audio/audio_classifier) с прямой ссылкой на [модель Google LiteRT Community MediaPipe-AudioClassifier-YAMNet](https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet). Apache-2.0, TFLite classification v1, 4 126 810 байт, SHA-256 `4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf`; встроенный label map 521 класса, SHA-256 `8e1267a120c1932b7273c0d0e0c5529edbb9a35512b437b1c8982baa59047051`, обе контрольные суммы совпали с опубликованными.
- [Официальная карточка Google YAMNet v1](https://www.kaggle.com/models/google/yamnet/tfLite/classification-tflite/1) объясняет, что оценки не откалиброваны между классами; перенос домена не гарантирован. Исходный YAMNet обучен на AudioSet, не на проверенном наборе естественных событий этого проекта.
- [Google LiteRT 2.5.0](https://pypi.org/project/ai-edge-litert/2.5.0/), Python 3.12.16 x86-64, NumPy 2.5.5, SciPy 1.17.0; CPU XNNPACK, один поток; input `[15600]` float32 mono 16 kHz, output `[1,521]`. 762 полных 0.975-s окна, hop 0.4875 s, последнее окно точно к концу записи, без padding. Ресемплинг scipy polyphase 160/441, int16/32768 без peak normalization. 18 отсчётов ресемплинга потребовали clamp к диапазону модели, оригиналы не менялись.
- Перед анализом зафиксирован `RULE_FROZEN.json`: SHA-256 `42b98e3019202462d6421073d03b154de7a002f55aa4fab5558f810651db4d00`. Флаг review: любая оценка в группе >=0.10 либо класс группы в top-3 с оценкой >=0.05. Повышенный приоритет: >=0.50 в одном окне или >=0.25 в двух (перекрытие не означает независимость). Для заранее выбранных целевых/близких классов есть отдельный флаг отсутствия подтверждающей подсказки; ближайшие окна к энергетическим prior/target используются только как адреса для разметчика. Это НЕ вероятности, НЕ точные onset и НЕ доказательство музыкального содержания или отсутствия речи.

## Результаты (число записей; флаги могут перекрываться)

| Группа | 34 все | 24 creator-disjoint, non-Foley, energy proxy PASS |
|---|---:|---:|
| Music/singing review | 9 | 5 |
| Instrument review (включая bells) | 8 | 4 |
| Speech/voice review | 11 | 8 |
| Любой music/instrument/speech/broadcast HOLD | 17 | 10 |
| Из HOLD повышенный приоритет | 3 | 1 |
| Нет поддержки target metadata | 4 | 1 |
| Доминирующий несвязанный класс | 13 | 8 |
| Нет поддержки в окне prior или target | 8 | 6 |
| Любой флаг classifier review | 24 | 15 |
| Человек подтвердил естественное событие | 0 | 0 |
| READY | 0 | 0 |

В 24 независимых по известным creator/source ID кандидатах: cal repeat 10 (5 HOLD), cal impact 9 (4 HOLD), confirm repeat 3 (0 HOLD), confirm impact 2 (1 HOLD). Не считать остаток прошедшей разметкой. YAMNet может принять ритмические шаги/удары/металлический звон за инструменты/музыку; отрицательный флаг также не гарантирует отсутствие речи/музыки. Ручная разметка нужна **всем** 34; HOLD 17 особенно, без train/cal/confirm до явной проверки, включая подозрение на музыку. Ранее исключённые 7 legacy creator overlap не возвращаются в независимый holdout; Foley остаётся исключён из natural scope. Не использовать результаты восстановления или модельные оценки эффективности для выбора holdout.

Время полного CPU прохода 2.33 s (включает чтение и ресемплинг; 378.257 s исходного звука); повтор 2.43 s, byte-identical private flags и CSV, aggregate совпал кроме времени. Синтетический smoke PASS (finite/range/repeatability/nonconstant impulse vs silence). Скорость не измерение real-world качества.

## Воспроизводимость и безопасная разметка

`classify_local.py` запускается только с уже разрешённым private входом и его существующими raw SHA, PCM SHA и QC инвентарём. Не скачивает аудио и не вызывает сеть. Получение модели: только официальная ссылка из документации выше; сверить SHA до запуска. Встроенный `yamnet_label_list.txt` получается из проверенного TFLite ZIP metadata; сверить SHA до запуска. Установить точные версии CPU зависимостей в отдельный venv, не использовать пользовательские пути в публичных отчётах.

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python classify_local.py \
  --input-dir <private_existing_FSD_inventory> --rule RULE_FROZEN.json \
  --model yamnet.tflite --labels yamnet_label_list.txt --out <new_private_output>
```

Первому независимому разметчику лучше дать отдельный PRIVATE_blind_annotation.csv без оценок модели, чтобы снизить смещение; исходные роли и energy proxy timestamps — только подсказки. Отметить реальное наличие музыки/речи/инструмента, естественность эффекта, совпадение типа prior и target, фактические интервалы onset/offset и источники помех. Второй проход: оценить расхождения и classifier flags в отдельном PRIVATE_human_review.csv. Сомнительные случаи оставить quarantine/reject, не заменять по результату будущей модели. Не прослушивать и не публиковать подозреваемую музыку в ответе ассистента. Публичный архив содержит только это описание, aggregate, правило и воспроизводимый код; нет файлов аудио, private IDs, списка будущих holdout, весов или точных времён отдельных записей.
