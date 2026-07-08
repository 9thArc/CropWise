# CropWise Voice Assistant (Web)

Multilingual floating chat widget with keyword-based dashboard navigation, browser speech-to-text (STT), and text-to-speech (TTS). Runs entirely in the browser for navigation — no backend required for MVP.

## Browser support

| Feature | Chrome / Edge (recommended) | Firefox | Safari |
|--------|-----------------------------|---------|--------|
| Text chat | Yes | Yes | Yes |
| Tab navigation (keywords) | Yes | Yes | Yes |
| Speech-to-text (mic) | Yes | **No** — mic disabled with tooltip | Partial |
| Text-to-speech (Listen) | Yes | Yes | Yes |

**Recommended:** Microsoft Edge or Google Chrome on Windows for best Hindi/Gujarati voice support.

## Language caveats

- **STT:** Set via `en-IN`, `hi-IN`, `gu-IN`. Accuracy for Hindi/Gujarati varies by browser and OS.
- **TTS:** If `gu-IN` or `hi-IN` voice is missing, the app reads in English and shows: *"Voice not available for this language — reading in English."*
- **Chat language** uses the same `TranslationProvider` as the rest of the app (`br:language` in localStorage). The 3-way toggle in the chat header sets English / Gujarati / Hindi.

## How navigation works

The widget dispatches a browser event; `Dashboard.jsx` listens and calls `setActiveTab`:

```js
window.dispatchEvent(new CustomEvent('cropwise:navigate', { detail: { tab: 'disease' } }));
```

Navigation only switches tabs when the current route is `/dashboard`. On Login/Registration, the bot still answers questions but shows a notice to log in first.

## Manual testing (3 languages)

1. Start dev servers: from repo root, `npm run dev` (client `:5173`, AIML `:8001`).
2. Log in, complete registration, open **Dashboard**.
3. Click the green chat button (bottom-right).

### English
- Type: `show me disease check` → Disease Scan tab opens.
- Type: `what is CropWise` → FAQ reply.
- Click **Listen** on a bot message → TTS plays.

### Hindi
- Switch header to **हिन्दी**.
- Type: `मंडी भाव दिखाओ` → Mandi Prices tab.
- Type: `फसल की बीमारी जांचें` → Disease Scan tab.

### Gujarati
- Switch header to **ગુજરાતી**.
- Type: `મંડી ભાવ બતાવો` → Mandi Prices tab.
- Type: `પાક રોગ તપાસો` → Disease Scan tab.

### Voice input (Chrome/Edge)
- Tap mic, say *"show mandi prices"*, wait for transcription, press **Send** (or wait for auto-stop).

## Files

| File | Role |
|------|------|
| `VoiceAssistantWidget.jsx` | FAB + panel UI |
| `ChatBubble.jsx` | Message + Listen button |
| `intentMatcher.js` | Keywords, FAQ, `matchIntentByLLM()` stub |
| `navigationMap.js` | Valid tab ids + `navigateToTab()` |
| `useSpeechRecognition.js` | Web Speech API STT hook |
| `useSpeechSynthesis.js` | Web Speech API TTS hook |

## Optional LLM backend

Not implemented in this MVP. `matchIntentByLLM()` in `intentMatcher.js` always returns `null`. To add later, create `AIML/voice_assistant/` and a Vite proxy `/voice-assistant-api`.
