# DATA — FUSS raw source pool: metadata-only feasibility, NO-GO

**Решение: не приобретать через текущую публичную структуру архива.** 2026-12-26 UTC. Отрицательный результат отдельного поиска новых независимых реальных источников для Sound Muffle Decoder. Обучение/инференс/E6/аудио не использовались. **0 подтверждённых новых пригодных физических групп, actual eligible count неизвестен.** Это не утверждение, что в FUSS нет полезных записей.

## Официальные сведения

- [Zenodo FUSS 3710392](https://zenodo.org/records/3710392) (версия 1.1, 2020) и [релиз 3743844](https://zenodo.org/records/3743844). Оба публикуют FUSS_fsd_data.tar.gz, приблизительно 1.9 GB, с одинаковым опубликованным MD5 79742c73e0d4164f35207e6e74487098. Полный файл не скачивали, MD5 самостоятельно не пересчитывали.
- [Документация и лицензия Google Research](https://github.com/google-research/sound-separation/blob/master/datasets/fuss/FUSS_license_doc/README.md): индивидуальные исходные записи объявлены CC0, curated/mixed dataset — CC BY 4.0. Источник — Freesound, формат mono 16kHz PCM16. Отбор из prerelease FSD50K по вероятному одному типу звука; отдельные semantic labels raw файлов не предоставляются. CC0 и single-type screening не гарантируют отсутствие музыки, речи или неподходящих физических источников.
- FUSS train/validation происходят из FSD dev с раздельными авторами внутри FUSS; eval — из FSD eval. **Eval исключён.** Это не доказывает независимость от FSD/ESC/истории проекта: FUSS — производная от родственных Freesound источников, не новый независимый корпус.

## Проверка маршрута приобретения

Только официальные страницы и публичный tree/code [Google Research FUSS](https://github.com/google-research/sound-separation/tree/master/datasets/fuss), без обращения к медиабайтам. В проверенной структуре не найден отдельно опубликованный original-ID/source roster, индекс сжатых членов или официальный индивидуальный selective endpoint. Это ограниченный вывод, не доказательство глобального отсутствия.

- [get_raw_data.sh](https://github.com/google-research/sound-separation/blob/master/datasets/fuss/get_raw_data.sh), git blob SHA1 d68225f165184117d208c6bbb2e1f99a6eebfd92: штатный путь скачивает полный gzip TAR и распаковывает целиком.
- [make_fg_bg_file_lists.py](https://github.com/google-research/sound-separation/blob/master/datasets/fuss/make_fg_bg_file_lists.py), git blob SHA1 44de8fa8dba64d6b0eb6d6a19a409d6c14bbb48d: список foreground/background строится glob по уже распакованным локальным WAV, не через отдельный metadata endpoint.
- [setup.sh](https://github.com/google-research/sound-separation/blob/master/datasets/fuss/setup.sh), git blob SHA1 b4b16deaa15bafd80912fe579a14ff74bc78caa0: указывает на официальный сырой TAR.GZ. Каталог FUSS_license_doc содержит README и LICENSE-DATASET, отдельного raw-ID manifest нет.

В отличие от ZIP FSD50K/VCTK, **обычный gzip-compressed TAR не имеет ZIP central directory**. Без специально опубликованного индекса нельзя получить точные заголовки нужных членов одним bounded tail Range. Sequential чтение/распаковка с начала потребовала бы получения неизвестных аудиочленов, включая потенциально музыкальные и неподходящие записи. Поэтому не выполнялись ни HEAD/Range GET к сырому архиву, ни скачивание полного/частичного смешанного архива. Лимит metadata-only 15 MB не отменяет это ограничение. Не использовались обходы, альтернативный хост, аккаунты или неавторизованное скачивание.

## Сколько новых источников получено

| Проверка | Результат |
|---|---:|
| Скачанные аудио/аудиобайты | 0 / 0 |
| Подтверждённые fresh eligible physical groups | 0 |
| Фактическое число новых подходящих FUSS-источников | неизвестно |
| Точное пересечение с прежними источниками/авторами | неизвестно |
| READY / optimizer steps | false / 0 |

Нельзя засчитывать FSD metadata prospects в FUSS или измерить пересечение по физическим FS ID, ESC denylist, legacy creators и фиксированным/приобретённым источникам без отдельного подтверждённого FUSS roster. Закрытые прошлые записи/holdout не открывались. Нулевая подтверждённая выборка означает остановку по доступности и воспроизводимости, не отрицательную оценку акустики FUSS.

## Условие повторного рассмотрения

Требуется официальный отдельный manifest original Freesound IDs и законный bounded per-file/member access. Затем до любых аудиозагрузок: join с разрешёнными FSD dev metadata, CC0/совместимые права и строгие nonmusic классы/описания, полный ESC source exclusion, legacy creator/session и приобретённые/фиксированные ID exclusion; исключить eval и неясный provenance. Только после нового зарегистрированного малого пилота и отдельного согласования возможна техническая и семантическая QC. Не обходить прежние неудавшиеся FSD запросы через FUSS.
