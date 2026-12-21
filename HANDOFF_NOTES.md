# Handoff Notes — Восстановление удалённого шума после шумодава

Актуальный контекст после завершения Фаз 1–10. Полный сводный отчёт: [`RESULTS_REPORT.md`](RESULTS_REPORT.md).

## 1. Цель и окружение

- **Цель:** проверить, можно ли восстановить аудио *удалённого шума* (включая фоновый голос: `loudspeaker_voice`, `distant_voice`, `babble`, `single_bg_speaker`), имея **только выход шумодава**. Оценивать всегда по `N% / S_fg% / Garb%`, `SDR_true`, `SI_SDR_n`, `N>S`, `env_r`, `gap_supp_dB`, `wav_LSD`, `clean_gap_dB`, и **обязательно сравнивать с `denoised_in` и `oracle_sub = x̂ − α·s_fg`**. (`STOI` смотреть только вместе с `N% / r_n / SDR`!)
- **Железо:** Windows, **AMD Ryzen AI 9 365 w/ Radeon 880M** (10c/20t), **15.6 ГБ ОЗУ**, CUDA нет, `torch 2.6.0+cpu`, Python 3.11.9.
- **Диск:** свободно ~297 ГБ на `C:`; пользователь разрешил расширять место под датасеты *по согласованию* (сейчас есть распакованные LibriSpeech `dev-clean + test-clean` и `ESC-50`, а также нетронутые архивы `data/raw/*.tar.gz/*.zip` = 1.33 ГБ).
- **Пакеты:** `soundfile`, `librosa`, `noisereduce`, `onnxruntime`, `pyrnnoise`, `deepfilternet-slim`, `denoiser` (`dns64`), `av` (`PyAV`: `libopus`, `libmp3lame`, `aac`), `pystoi 0.4.1`, `transformers`, `torchaudio`.

---

## 2. Ключевые модули (`src/`)

- `audio_utils.py` — STFT/iSTFT, `mix_at_active_snr`, добавлены `active_rms`, `measure_effective_snr_db`, `snr_bucket`.
- `bg_voice_fx.py` — **исправлен холодный старт реверберации** (`out_len` срез с хвоста после пре-ролла), добавлен `apply_fg_room_reverb`.
- `dataset.py` — для `distant_voice` и `loudspeaker_voice` берёт пре-ролл `1.5 с` перед свёрткой с RIR.
- `denoisers.py` — 9 шумодавов (все нейросетевые проверены с `lag = 0`).
- `losses.py` *(новое)* — ненасыщающие `l_garb_abs = resid_pow / vna`, `l_sp_abs = proj_s_pow / vna`, `l_nmse`, `l_sdr`, `complex_compressed_l1`, `speech_bin_leak_loss`, `multi_res_stft_loss` (только на восстановимую речь `ŝ` / вспомогательную голову спектра, **НЕ** на `wav_hat`!).
- `models.py` — backward-compatible `NoiseRecoverUNet` (плюс опция `use_log_gain=True`, `[-52 dB, +39 dB]`), `DualPathTFBlock`, `DualPathGRUUNet`, `SingleStageGRUUNet`, `TwoStageBGVoiceNet`, **`BGVoicePITSeparator`** (2-stem uPIT/ordered Dual-Path BiGRU, 126k параметров при `b=12, dp=2`).
- `metrics_extra.py` *(новое)* — `decomp_np`, `oracle_sub_np`, `stoi_safe`, `evaluate_predictions_df`, `summarize_metrics_df`, `clean_gap_from_df`, `save_honest_wav`.
- Скрипты экспериментов:
  - `exp1`–`exp8` — базовые фазы (сохранены без поломки совместимости).
  - `exp9_two_stage_bgvoice.py` — абляция `unet_log` vs `single_gru` vs `two_stage` на `deepfilternet` + создание `bench_v3_steady_test` (без cold-start, `SNR 0..12 dB`).
  - `exp9b_pit_separator.py` — **гибридный uPIT 2-stem сепаратор** на всех 4 шумодавах (`deepfilternet`, `dns64`, `noisereduce_stat`, `specsub_soft`). Поддерживает инкрементальный мерж `exp9b_pit_*_rows.csv`.
  - `exp10_robustness_and_gate.py` — `clean`-гейты поверх `exp9b_pit_v2`, кодек-устойчивый `Denoiser-ID` роутер (7 шумодавов), кодек-устойчивые классификаторы шума (10 классов), `DF3 multiatten` (`6..100 dB`).
  - `export_demo_2pairs.py` — обновлён на **честный единый масштаб громкости** + отдельную копию `*_cap12dB.wav` + `--model-tag`.

---

## 3. Кэши, веса и метрики

- **Кэши (`data/cache/`):**
  - `bench_v1/` (1 500 / 250 / 300, 7 шумодавов, `float32`)
  - `bench_v2_bgvoice/` (1 600 / 320 / 320, 4 шумодава)
  - `bench_v3_steady_test/` (170 клипов, **steady-state reverb**, `SNR 0..12 dB`, 4 шумодава)
  - `df3_multiatten/` (600 / 120 / 180, `DF3 atten_lim_db` ∈ `[6, 12, 20, 30, 60, 100]`)
- **Новые веса (`results/checkpoints/`):**
  - `exp9_{unet_log,single_gru,two_stage}_bg_voice_deepfilternet_ablation.pt`
  - `exp9b_pit_bg_voice_{deepfilternet,dns64,noisereduce_stat,specsub_soft}.pt`
  - `exp10_clean_gate_{deepfilternet,dns64,noisereduce_stat,specsub_soft}.pt`
  - `exp10_denoiser_id_robust.pt`
  - `exp10_cls_robust_{deepfilternet,dns64,noisereduce_stat,specsub_soft}.pt`
  - `exp10_df3_multiatten_single_gru.pt`
- **Ключевые таблицы (`results/metrics/`):**
  - `exp9_bg_voice_ablation_summary.csv`, `exp9b_pit_summary.csv` (+ per-denoiser `exp9b_pit_*_rows.csv`)
  - `exp10_clean_gates.csv`, `exp10_router_codec_robust.csv`, `exp10_cls_codec_robust.csv`, `exp10_df3_multiatten.csv`
- **Демо (`results/`):**
  - `demo_phase9/v2_pit/`, `demo_phase9/steady_pit/`, `demo_phase9/v2_bg_voice/`, `demo_phase9/steady_bg_voice/`
  - `demo_2pairs_honest/`, `demo_2pairs_v3_clean/`, `demo_bgvoice/`

---

## 4. Главные доказанные результаты Фаз 9–10

1. **`exp9b_pit_v2` (вслепую) vs `exp8` на `bench_v2_test` (`N%`):**
   - `deepfilternet`: `babble 0.9 → 23.3%`, `distant 1.1 → 17.2%`, `loudspeaker 5.0 → 21.6%` (`oracle_sub 8.6%`!), `single_bg 0.4 → 10.4%` (`pit_oracle_perm 32.4%`, `r_n=0.51`).
   - `dns64`: `babble 2.0 → 21.6%`, `distant 2.1 → 9.4%`, `loudspeaker 5.2 → 12.4%`, `single_bg 0.7 → 11.4%` (`pit_oracle_perm 31.8%`, `r_n=0.48`).
   - `noisereduce_stat`: `babble 31.3 → 42.5%`, `distant 46.3 → 50.9%` (`oracle_sub 40.6%`), `loudspeaker 60.5 → 57.5%` (steady: `60.9%`, `S_fg=4.3%`), `single_bg 10.0 → 20.4%` (`pit_oracle_perm 35.9%`).
   - `specsub_soft`: `babble 22.2 → 43.8%`, `distant 32.6 → 49.0%`, `loudspeaker 50.6 → 54.2%`, `single_bg 7.3 → 22.0%` (`pit_oracle_perm 39.9%`).
2. **Устойчивость (Фаза 10):**
   - `clean`-гейты подняли `clean_gap`: `DF3 +2.8 → +10.9 dB`, `DNS64 +5.0 → +40.8 dB`, `NR +15.6 → +79.1 dB`, `specsub +17.9 → +80.1 dB` (потеря `N%`: `−0.12…−0.70 п.п.`).
   - Кодек-устойчивый роутер (7 шумодавов): `float32 93.3%`, `mp3_128k 92.1%` (+24.4), `mp3_64k 92.1%` (+33.4), `opus_32k 87.7%` (+41.3), `opus_16k 79.3%` (+37.7).
   - Кодек-устойчивые классификаторы: `DF3 mp3_64k 20.7 → 42.7%`, `DNS64 mp3_64k 11.0 → 32.0%`, `NR mp3_64k 40.3 → 54.7%`, `specsub mp3_64k 37.3 → 56.3%`.
   - `DF3 multiatten_single_gru`: `6 dB: 43.2%`, `12 dB: 41.1%`, **`20 dB: 40.1%` (в 2× выше `oracle_sub 20.6%`!)**, `30 dB: 22.4%` (выше `oracle_sub 17.4%`).

---

## 5. Следующие шаги (Фаза 11)

1. **Масштабирование `BGVoicePITSeparator` (`base_ch=20..24, n_dp=3..4`) + онлайн-микширование** (особенно на `DF3 atten_lim_db = 6..20 dB`, где огромный запас до `oracle_sub = 87.6%`, и с раздельным штрафом `S_fg%` для `specsub_soft` / `NR`).
2. **Замороженный Stage 1 (`exp9b_pit.detach()`) → Stage 2 `ResidualCleaner`**, чтобы дожать `S_fg%` ниже `3–5%` на `noisereduce_stat` и `specsub_soft` без коллапса Stage 1.
3. **Разборчивость через локальный ASR** (`transformers` уже установлен: Whisper tiny/base или Wav2Vec2) на `loudspeaker_voice`, `distant_voice`, `single_bg_speaker`.
4. **Реальные данные (согласовать диск с пользователем):** `DEMAND`, `MUSAN`, `OpenSLR SLR28` (настоящие RIR), `LibriSpeech train-clean-100`, плюс тест на живых записях Zoom / Discord / Krisp / микрофона.
5. **Обновить `exp9`/`exp10` на оставшиеся шумодавы:** `rnnoise`, `wiener_dd`, `specsub_hard` (+ кэшировать `noisereduce_nonstat`, `mmse_lsa`), и обучить `non_voice`-специалист для `DF3`/`DNS64` без `single_bg_speaker`.
