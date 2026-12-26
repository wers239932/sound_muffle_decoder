# DATA v0 — лицензированные независимые источники для Sound Muffle
**Metadata feasibility only.** 2026-12-26 UTC, код проекта fe16c5b1f9b0c1a5b098466f8ed67589d83eb615. 0 аудиозагрузок, 0 optimizer updates, 0 inference, не открывались E6/test/fold5 waveforms. B1 NO_GO (23/24 исходников) остаётся неизменным. Этот опыт проверяет, есть ли разумный новый пул до инвестиций в аудио и training.

## Результат
Скачаны лишь 3 official metadata/doc archives FSD50K (~7.04 MB суммарно) и публичный `esc50.csv` (denylist original source IDs). Официальные MD5 всех 3 совпали; SHA256 и исходные URL зафиксированы в `official_metadata_receipt.json` и `counts.json`. 
FSD50K dev: 40 966 исходных клипов (36 796 train +4 170 val), из них 14 959 CC0, 20 017 CC BY3.0, 4 616 CC BY-NC, 1 374 Sampling+ (последние две лицензии не допускаем). Исключены все 1 524 оригинальных ESC src_file ID **только по публичной метаинформации**; overlap с FSD50K dev — 425. FSD eval не использовали. Нельзя объединять эти datasets без source dedup.
Filter: conservative co-label sets + ≥2 PP ("present and predominant") votes по target, CC0/CC BY, exclude ESC, дополнительно blacklist очевидных music/voice/loop/synth в title/tags. Повторные/разные labels одной записи не увеличивают число unique IDs.

| Target | CC0/BY no ESC | strict labels + ≥2 PP | after title/tag filter | distinct uploaders after |
|---|---:|---:|---:|---:|
| Walk_and_footsteps |321|190|182|104|
| Knock |228|200|199|57|
| Tap |228|179|163|51|
| Thump_and_thud |273|181|166|44|
| Slam |306|102|101|66|
| Clapping |355|256|194|73|
| Wind |272|109|107|52|
| Fire |317|127|122|81|
| Siren |66|17|13|11|
| Church_bell |61|28|28|17|

**1 275 unique metadata prospects**; устойчивый пул повторных событий/ударов реалистичен, редко встречающиеся siren/bell требуют отдельной подборки. Это не 1 275 проверенных sound recordings: duration отсутствует в metadata zip, не проверены current license/availability, односоставность аудио, natural preceding/target events, pack/session, near-duplicate и speech provenance. Не скачивать весь список. Exact candidate roster, selected IDs или будущие cal/confirm assignments **не входят в публичный отчёт** и не используются в train. 
Повторный запуск publication variant фильтра на pinned archives дал побайтово идентичный aggregate `counts.json`. Скрипт по умолчанию и вообще генерирует только aggregate, не выгружает candidate IDs.

## Источники, лицензии и доступ
- [FSD50K official](https://zenodo.org/records/4060432) — 51 197 clips, 200 classes, 0.3–30s. Curated dataset CC BY4.0 (официальный LICENSE-DATASET), individual clips имеют свои CC лицензии. В метаданных clip license и uploader; recheck на оригинальном сервисе до получения. Whole dev audio ~18.41 GB содержит также музыкальные/неподходящие лицензии, не скачивать целиком. [Freesound official API](https://freesound.org/docs/api/resources_apiv2.html), [auth](https://freesound.org/docs/api/authentication.html), [API terms](https://freesound.org/docs/api/terms_of_use.html): metadata can use developer token, original download requires OAuth2; free API для noncommercial, коммерческое использование API требует отдельного согласования. CC0/CC BY лицензия записи не отменяет API terms и auth. Когда наступит acquisition stage, попросить владельца только об официальном consent и согласовать бюджет; не секреты в чат, не обход авторизации, не превью вместо оригинального source. До этого никакой регистрации/аудио.
- [FUSS official](https://zenodo.org/records/3710392) — источник raw pool CC0, curated dataset CC BY4, likely single sound, raw archive 1.9 GB publicly available without Freesound login. Но он состоит из FSD50K prerelease и включает разные акустические типы без class list; не independent corpus, не скачивать bulk без подтверждённой нет музыкальных/других неподходящих записей. Возможен только vetted selective acquisition if legitimate host offers individual originals.
- [Wikimedia Commons reuse](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia) — публично доступные отдельные environmental recordings под CC0/public domain/CC BY, без Freesound account, индивидуальные file description/author/license проверять через официальные страницы и [imageinfo metadata](https://www.mediawiki.org/wiki/API:Imageinfo). Это запасной путь для небольшой independent collection; факт permissive лицензии файла не гарантирует clean source, нужную длительность или достаточное число. Не считать Commons copies отдельным source при совпадении Freesound/другого исходника; не открывались audio links. 
- [ESC-50](https://github.com/karolpiczak/ESC-50) — 2000×5s, original src_file; whole dataset CC BY-NC except ESC-10 CC BY; folds1–3 train,4 val,5 sealed. [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) — 8732 ≤4s, original fsID; research noncommercial CC BY-NC3.0. Низкий приоритет из-за длины/классов/possible source overlap. Музыку и неизвестные права исключить.
- Speech: [OpenSLR LibriSpeech](https://openslr.org/12/) CC BY4.0; проект `src/prepare_bench_v4_real.py` уже использует train-clean-100 и старые dev/test-clean speakers. Независимая speech-кандидатная часть — train-clean-360, 104014 rows по [OpenSLR dataset card](https://huggingface.co/datasets/openslr/librispeech_asr). Проверено metadata-only [official /rows API](https://huggingface.co/docs/dataset-viewer/rows): config=clean split=train.360,length=1, total104014, speaker_id/chapter_id/id доступны, audio URL не открывали; будущий selective access вместо полного 21.5GiB tar. Canonical numeric speaker/utterance/chapter + content hash, disjoint from existing speaker manifest; не LibriTTS (те же источники).

## Decision / gates
1. После B2c и отдельного согласования приобретать минимальный subset, не всю базу. New B1-extension preregistered, прежние 23 диагностические; **не добавлять post-hoc одну хорошую 24-ю**. Новые cal/confirm независимы, желательно ≥40 recording groups каждой repeat/impact семьи в каждой части (min 24, fixed before model results). Пример расхода: 160×10s mono44.1k PCM16 ≈141MB raw, actual filesize varies. Сначала duration>=4–6s, clean single-source, no music/protected/unknown or unrelated speech; достаточная естественная prior/target последовательность. Честно остановиться если не набирается. 
2. Canonical physical group: Freesound integer source ID across datasets/takes, uploader/pack/session, raw SHA, normalized 16k mono content SHA + near-duplicate crop/overlap check; keep graph component in one split. Speaker/chapter/content identity and RIR/noise recording-scene disjoint. Не читать E6 waveforms для dedup: полный ESC ID denylist. Не смешивать cal/confirm в train, не раскрывать их source identities в Git до завершения.
3. Никаких искусственных repeats в test: actual prior/target 4s chronology, target [1,2)s, B1 frozen aperture/rms/guard, fixed alpha pattern, common speech/scale, denoise full 4s, q/parity and outside-event controls. Повторы одной физической записи считаются одним cluster. Отдельные negatives/clean-tail and source-cluster bootstrap. До подтверждения валидного детектора — только физическая диагностика, production false.
4. Затем отдельный matched DATA-DIVERSITY A/B: заранее замена фиксированной доли repeated train source recordings, те же scene count/category/SNR/foreground/clean/denoiser/init/loss/updates; не смешивать изменение ширины/числа смесей/SNR. Варьировать именно источник. Нужны независимые seeds+safe gates, отдельный разрешённый train run.

## Reproduce
Fetch only the four metadata entries named in `official_metadata_receipt.json` into a new local folder. Run `python -B count_candidates.py METADATA_DIR --out NEW_OUTPUT_DIR`. Standard library only; exact SHA checks fail closed; outputs aggregate counts.json (no CSV and no raw audio).
Dataset citations: Fonseca et al., IEEE/ACM TASLP 2022 DOI 10.1109/TASLP.2021.3133208; Piczak, ACM MM 2015; for actual acquired sounds follow each public creator's attribution requirements. 
