# Задание агенту · запусти и проконтролируй B15

Работай в PowerShell из корня sound_muffle_decoder на Windows. Цель — завершить короткий тест smoke, затем большой парный эксперимент full на бесплатной T4, сохранить результаты на этом компьютере и написать отчёт. Прочитай COLAB_B15_RU.md. Не меняй код, параметры, очередь Phase 19, Mac, GitHub и E6. Не запускай другие эксперименты. Не трать платные CU и не покупай подписки. Не отправляй на VM ничего сверх подготовленного пакета и контрольных точек. Не показывай содержимое sessions.json.

## 1. Подготовка

Первой командой Colab выполни colab skill и прочитай вывод. Используй отдельное состояние CLI. В одной консоли PowerShell выполни следующее.

~~~powershell
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$py = (Resolve-Path .\.audit-env\Scripts\python.exe).Path
$homeB15 = Join-Path $PWD 'runs/b15'
New-Item -ItemType Directory -Force -Path $homeB15 | Out-Null
$cfg = Join-Path $homeB15 'inspect.json'
colab --config $cfg skill
colab --config $cfg sessions
colab --config $cfg usage
~~~

При ошибке CLI, неизвестном балансе, балансе выше нуля, признаках платного расходования или активном чужом GPU остановись и сообщи причину. Не закрывай чужие сессии, включая [?]. Если есть runs/b15/active.json, сначала перейди к пункту 4. Не запускай два контроллера одновременно.

~~~powershell
& $py -m unittest discover -s tests -p 'test_b15_*.py'
if ($LASTEXITCODE) { throw 'Tests failed' }
if (!(Test-Path runs/b15/bundle.zip)) {
    & $py -m src.b15_prepare
    if ($LASTEXITCODE) { throw 'Bundle preparation failed' }
}
if ((Get-FileHash runs/b15/bundle.zip).Hash -ne (Get-Content runs/b15/bundle.sha256 -Raw).Trim()) { throw 'Bundle SHA mismatch' }
& $py -m src.b15_colab smoke --status
& $py -m src.b15_colab full --status
~~~

В тесте повреждённого архива сообщения INVALID в временной папке ожидаемы при итоговом OK. В рабочих каталогах INVALID требует проверки. При отсутствии исходной панели не создавай случайную замену.

## 2. Запуск

Контроллер сам проверяет сессии и баланс перед созданием VM. Не запускай colab new вручную. Запускай команды по очереди, оставь процесс работающим до выхода. При ограниченном времени инструмента продолжай читать тот же процесс по его ID. Не повторяй запуск по таймауту чтения.

~~~powershell
& $py -u -m src.b15_colab smoke 2>&1 | Tee-Object -FilePath runs/b15/smoke.log -Append
if ($LASTEXITCODE) { throw 'Smoke failed' }
& $py -m src.b15_colab smoke --status
& $py -m src.b15_report smoke
~~~

Продолжай только после 8/8, SMOKE ONLY и подтверждения остановки своей VM. При повторном вызове завершённый режим пропускается. Если GPU больше недоступен, сохрани результат smoke и остановись.

~~~powershell
& $py -u -m src.b15_colab full 2>&1 | Tee-Object -FilePath runs/b15/full.log -Append
if ($LASTEXITCODE) { throw 'Full interrupted' }
& $py -m src.b15_report full
~~~

## 3. Мониторинг

Каждые 3–5 минут проверь локальный прогресс из другого терминала в том же каталоге. Подставь smoke вместо full во время короткой проверки.

~~~powershell
Get-Content runs/b15/full.log -Tail 12
& .\.audit-env\Scripts\python.exe -m src.b15_colab full --status
~~~

Считай прогресс только по VERIFIED и результату --status. Процесс может долго передавать пакет или оценивать модель. Не прерывай работающий блок из-за отсутствия строк. При ошибке дождись finally и проверь сессии. При исчерпании квоты не повторяй выделение VM в цикле, не обходи лимиты и не переходи на CPU. При сбое сети после восстановления связи повтори тот же режим один раз, только если предыдущий процесс завершён, VM освобождена и лимит доступен. При NaN, OOM, несовпадении хешей или среды остановись и сообщи точную ошибку.

## 4. Аварийное освобождение

Если active.json существует, сначала проверь, работает ли контроллер. Если работает, продолжай наблюдение. Если процесс точно завершился, прочитай имя и конфигурацию и сверь со списком.

~~~powershell
$r = Get-Content runs/b15/active.json -Raw | ConvertFrom-Json
$r.name
colab --config $r.config sessions
~~~

Только для подтверждённой собственной активной сессии с именем sm-b15- из этого файла выполни команды ниже. Никогда не используй --all.

~~~powershell
colab --config $r.config stop -s $r.name
colab --config $r.config sessions
~~~

Если процесс завершён и отсутствие своей VM подтверждено, переименуй оставшийся active.json в active-<текущее время>.bak. При сомнении в принадлежности VM ничего не останавливай, сообщи пользователю. После любой серии проверь colab --config $cfg sessions и colab --config $cfg usage.

## 5. Отчёт

Учитывай выводы RUN_LOG_19_MAC.md, раздел F. Отдельно сообщи screen_pass и fp_budget_ok. При провале бюджета или ненадёжности детектора не рекомендуй масштабирование. NCC-recall может расти при потере фона. Не сравнивай его напрямую с цифрами Mac. Старые прогнозы T09 s49 и s50 устарели, используй пересчёт из фазы 19.

Выполни python из .audit-env с аргументами -m src.b15_report full даже после частичного выполнения. Укажи подтверждённые шаги каждого seed, пути к ZIP и paired.csv, статус ресурсов и причину остановки. При неполном результате напиши INCOMPLETE и точную команду продолжения. При 1080/1080 на обоих seed покажи отдельно дельты SDR на 18/24/30/36 дБ, ошибку gain, clean RMS/p95/max20 относительно exp11c, S, transient SDR, события, FP/мин и oracle. Не подбирай лучшую эпоху. Не объявляй победу по одному seed. Не публикуй данные.
