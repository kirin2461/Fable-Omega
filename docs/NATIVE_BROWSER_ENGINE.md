# NativeBrowserEngine в Fable-Omega

`NativeBrowserEngine` — встроенный C++23-шлюз между Fable-Omega и браузером. Он принимает структурированные команды модели, проверяет их через политики безопасности и возвращает модели компактное состояние страницы.

Класс расположен в:

- `include/fable/browser/browser_engine.hpp`
- `src/browser/browser_engine.cpp`

Публичное имя всей системы — **Fable-Omega**. `NativeBrowserEngine` является внутренним браузерным компонентом Fable-Omega, а не отдельным продуктом.

## Назначение

Браузерный контур решает четыре задачи:

1. принимает команды, сгенерированные моделью;
2. проверяет URL и действие перед выполнением;
3. обращается к внешнему Chrome/Chromium через Chrome DevTools Protocol (CDP) или работает с локальной HTML-страницей;
4. преобразует результат в компактный `<browser_state>` для следующего шага генерации.

Поток выполнения:

```text
Fable-Omega
    │
    │ <browser_call>{...}</browser_call>
    ▼
parse_browser_call()
    │
    ▼
NativeBrowserEngine::execute_verified()
    │
    ├── policy checks / SOAR + CLIPS
    ├── CDP → Chrome/Chromium
    └── virtual page / offline HTML
    │
    ▼
BrowserSnapshot::to_compact_prompt_block()
    │
    ▼
<browser_state> → Fable-Omega
```

## Режимы работы

### CDP-режим

В CDP-режиме `NativeBrowserEngine` подключается к уже запущенному Chrome или Chromium через HTTP endpoint `/json/list` и WebSocket DevTools Protocol.

Компонент сам не является полноценным браузером: JavaScript, TLS, cookies, layout, redirects и Web API выполняет внешний Chromium.

Поддерживаемая схема:

```text
NativeBrowserEngine → localhost CDP → Chrome/Chromium → Internet
```

### Offline HTML-режим

`load_html_document()` загружает HTML-строку без сети. Этот режим нужен для:

- unit-тестов;
- демонстрационного стенда;
- работы без установленного Chrome;
- воспроизводимой проверки фильтрации скрытых узлов.

HTML преобразуется в упрощённый accessibility-подобный список элементов с ссылками `@e1`, `@e2` и так далее.

## Основные структуры

### `AxElementRef`

Описывает элемент страницы:

```cpp
struct AxElementRef {
    std::string ref_id;
    std::string role;
    std::string name;
    std::string value;
    std::string href;
    std::int64_t backend_node_id = 0;
    bool interactive = true;
};
```

`ref_id` используется в командах модели. Примеры:

```text
@e1
@e2
@e3
```

В offline-режиме это ссылка на элемент локального snapshot. В текущей реализации связь с реальным `backendNodeId` Chrome ещё не завершена.

### `BrowserSnapshot`

Хранит состояние страницы:

- текущий URL;
- title;
- доступные элементы;
- ошибки консоли;
- сетевые ошибки;
- размер исходного HTML;
- размер компактного snapshot;
- число удалённых скрытых или подозрительных узлов.

Метод `to_compact_prompt_block()` формирует текст для контекста модели:

```text
<browser_state url="https://example.test" title="Example">
  [@e1] textbox "Search" value=""
  [@e2] button "Submit"
  [@e3] link "Documentation" -> https://example.test/docs
</browser_state>
```

## Команды модели

Команда может быть JSON-объектом или коротким DSL.

### Открытие страницы

```json
{"op":"open","url":"https://example.com"}
```

или:

```text
open https://example.com
```

### Snapshot

```json
{"op":"snapshot","interactive_only":true}
```

### Заполнение поля

```json
{"op":"fill","target":"@e1","value":"fable omega"}
```

или:

```text
fill @e1 "fable omega"
```

### Нажатие кнопки или ссылки

```json
{"op":"click","target":"@e2"}
```

или:

```text
click @e2
```

### JavaScript

```json
{"op":"eval_js","target":"document.title"}
```

`eval_js` считается потенциально опасной операцией. В текущей версии он существует для CDP-интеграции, но перед использованием в агентном режиме должен быть ограничен политикой безопасности. См. TODO ниже.

## Интеграция с генерацией

Во время decode `FableOmegaRuntime::generate()` ищет завершённые блоки:

```text
<browser_call>...</browser_call>
```

После нахождения блока runtime:

1. разбирает payload через `parse_browser_call()`;
2. вызывает `execute_verified()`;
3. при ошибке добавляет `<browser_error>`;
4. при успехе добавляет полученный `<browser_state>` в ответный поток;
5. продолжает генерацию с обновлённым наблюдением.

Пример:

```text
<think>Нужно открыть документацию.</think>
<browser_call>{"op":"open","url":"https://example.com/docs"}</browser_call>
```

Ответ инструмента передаётся обратно в модель как наблюдение:

```text
<browser_state url="https://example.com/docs" title="Documentation">
  [@e1] heading "Documentation"
</browser_state>
```

## Безопасность

### Проверка схемы URL

`verify_url_safety()` блокирует следующие схемы:

```text
file://
javascript:
vbscript:
```

При наличии `ClipsReteLtmsEngine` блокировка также фиксируется как символический факт.

### Фильтрация HTML

В offline parser удаляются узлы, которые выглядят скрытыми или враждебными:

- `display:none`;
- `visibility:hidden`;
- `opacity:0`;
- `aria-hidden="true"`;
- атрибут `hidden`.

Это снижает риск передачи скрытых prompt injection инструкций в контекст модели. Фильтр эвристический и не является полноценной гарантией безопасности.

### Важное ограничение

Проверка URL не заменяет сетевой sandbox. Даже разрешённый `https://` URL может указывать на приватный IP, localhost или внутренний сервис. Для реального агентного режима требуется отдельная проверка DNS, IP и redirect chain.

## Запуск Chrome на Debian

Рекомендуется использовать отдельный профиль и слушать CDP только на loopback-интерфейсе:

```bash
chromium \
  --headless=new \
  --disable-gpu \
  --disable-extensions \
  --disable-background-networking \
  --disable-sync \
  --no-first-run \
  --user-data-dir=/tmp/fable-omega-browser-profile \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port=9222 \
  about:blank
```

После этого runtime может подключиться к endpoint:

```cpp
browser.attach_cdp_endpoint("127.0.0.1", 9222);
```

Не следует подключать Fable-Omega к обычному пользовательскому профилю Chrome: в нём могут находиться cookies, токены, открытые документы и другие приватные данные.

## Текущие ограничения

- `NativeBrowserEngine` управляет внешним Chromium, а не реализует HTML5/CSS/JavaScript engine.
- Offline HTML parser является упрощённым строковым parser-ом.
- В CDP-режиме доступность элементов пока не строится через полноценный `Accessibility.getFullAXTree`.
- `backend_node_id` не используется как полноценная связь с живым DOM-элементом.
- `click` и `fill` требуют дальнейшего связывания с CDP DOM/Input API.
- WebSocket-код пока не покрывает все случаи фрагментации, ping/pong, close frames и частичных сетевых операций.
- JSON-параметры CDP требуют строгого escaping.
- Состояние browser session не полностью сбрасывается вместе с `FableOmegaRuntime::reset_session_state()`.
- Сетевые лимиты, timeout, размер ответа и число redirect ещё не оформлены в единую policy configuration.

## TODO

### Безопасность — высокий приоритет

- [ ] Добавить allowlist схем: только `http` и `https`.
- [ ] Блокировать loopback, private, link-local, multicast и metadata IP ranges.
- [ ] Проверять IP после DNS resolve и после каждого redirect.
- [ ] Защититься от DNS rebinding.
- [ ] Ограничить допустимые TCP-порты.
- [ ] Запретить `eval_js` по умолчанию.
- [ ] Добавить режимы `disabled`, `safe` и `trusted` для `eval_js`.
- [ ] Запретить чтение cookies, localStorage, sessionStorage и browser filesystem в `safe` режиме.
- [ ] Запретить загрузку и выгрузку локальных файлов без явного разрешения пользователя.
- [ ] Добавить лимит размера HTML, ответа CDP и snapshot.
- [ ] Добавить timeout на HTTP, WebSocket и выполнение browser action.
- [ ] Вести audit log: команда, URL, результат проверки, итоговое действие.

### CDP и сетевой транспорт

- [ ] Реализовать `send_all()` и `recv_exact()` для TCP.
- [ ] Обрабатывать частичные HTTP headers и WebSocket frames.
- [ ] Проверять WebSocket opcode, FIN, close и ping/pong.
- [ ] Добавить ограничение размера frame до выделения памяти.
- [ ] Добавить корректное JSON escaping для method, params, URL, expression и text.
- [ ] Проверять HTTP status code и `Content-Length`.
- [ ] Поддержать явный выбор CDP target вместо первого результата `/json/list`.
- [ ] Добавить повторное подключение после закрытия CDP-сессии.

### Accessibility и DOM

- [ ] Использовать `Accessibility.getFullAXTree` в CDP-режиме.
- [ ] Сопоставлять `@eN` с реальными `backendNodeId`.
- [ ] Реализовать click через `DOM.getBoxModel` и `Input.dispatchMouseEvent`.
- [ ] Реализовать fill через `DOM.focus` и `Input.insertText`.
- [ ] Добавить клавиатурные действия: `press`, `submit`, `back`, `reload`.
- [ ] Заменить строковый HTML parser на проверенный HTML parser либо оставить его только для offline tests.
- [ ] Обрабатывать динамическое обновление DOM после действия.
- [ ] Обновлять snapshot ID после каждой browser action и отклонять устаревшие refs.

### Runtime-интеграция

- [ ] Добавить `NativeBrowserEngine::reset_session()`.
- [ ] Вызывать reset browser state вместе с `FableOmegaRuntime::reset_session_state()`.
- [ ] Описать отдельный лимит browser observations в `GenerationConfig`.
- [ ] Ограничить количество последовательных browser calls за один ответ.
- [ ] Добавить явные статусы `ok`, `blocked`, `timeout`, `parse_error`, `transport_error`.
- [ ] Разделить browser observation и текстовый ответ модели в `GenerationResult`.
- [ ] Добавить structured tool result вместо конкатенации строк.

### Проверки

- [ ] Добавить offline tests для URL policy.
- [ ] Добавить tests для private IP, DNS rebinding и redirect chain.
- [ ] Добавить tests на скрытые DOM injection nodes.
- [ ] Добавить tests на stale `@eN` refs.
- [ ] Добавить integration test с локальным Chromium CDP.
- [ ] Запускать CDP integration tests под отдельным browser profile.
- [ ] Проверять отсутствие утечки cookies и локальных файлов в snapshots.
