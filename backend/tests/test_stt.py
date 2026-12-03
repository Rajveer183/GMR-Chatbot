"""Mic speech-to-text with Auto-detect (shared/stt.py): the language comes from the audio
model hearing the clip (Whisper's label mixes up Hindi-family languages), and the text is
in that language's own script."""

import unittest
from unittest import mock

from shared import stt

_REAL_LOCAL = stt._local   # setUp mocks stt._local; the real one is tested directly


class TranscribeTests(unittest.TestCase):
    def setUp(self):
        # The local IndicConformer service is off in these tests (its own tests are below).
        patcher = mock.patch.object(stt, "_local", return_value="")
        self.local = patcher.start()
        self.addCleanup(patcher.stop)

    def run_with(self, heard, *whisper_replies):
        calls = []

        def fake_whisper(audio, filename, content_type, language):
            calls.append(language)
            return whisper_replies[len(calls) - 1]

        with mock.patch.object(stt, "_whisper", side_effect=fake_whisper), \
                mock.patch.object(stt, "_hear", return_value=heard):
            return stt.transcribe(b"x"), calls

    def test_audio_model_text_used_when_in_script(self):
        result, calls = self.run_with({"language": "gu", "text": "કાશી જોનમાં કેટલી ફરિયાદો બાકી છે?"},
                                      {"text": "काशी जोन मा केटली फरियादो बाकी छे", "language": "Hindi"})
        self.assertEqual(result, {"text": "કાશી જોનમાં કેટલી ફરિયાદો બાકી છે?", "language": "gu"})
        self.assertEqual(calls, [None])

    def test_latin_transcript_retranscribed_in_script(self):
        # Seen live: Gemini named Punjabi right but wrote it in Latin letters.
        result, calls = self.run_with({"language": "pa", "text": "Kashi zone vich kinni shikayata baki han?"},
                                      {"text": "काशी जोन विच", "language": "Hindi"},
                                      {"text": "ਕਾਸ਼ੀ ਜ਼ੋਨ ਵਿੱਚ", "language": "Punjabi"})
        self.assertEqual(calls, [None, "pa"])
        self.assertEqual(result, {"text": "ਕਾਸ਼ੀ ਜ਼ੋਨ ਵਿੱਚ", "language": "pa"})

    def test_whisper_text_kept_when_labels_agree(self):
        result, calls = self.run_with({"language": "te", "text": "Kasi zone lo pending"},
                                      {"text": " గత నెల  మీటర్లు ", "language": "Telugu"})
        self.assertEqual(result, {"text": "గత నెల మీటర్లు", "language": "te"})
        self.assertEqual(calls, [None])

    def test_no_audio_model_whisper_label(self):
        result, calls = self.run_with(None, {"text": "how many meters", "language": "English"})
        self.assertEqual((result["language"], calls), ("en", [None]))

    def test_no_audio_model_urdu_as_hindi(self):
        result, calls = self.run_with(None, {"text": "پچھلے مہینے", "language": "urdu"},
                                      {"text": "पिछले महीने", "language": "hindi"})
        self.assertEqual(calls, [None, "hi"])
        self.assertEqual(result, {"text": "पिछले महीने", "language": "hi"})

    def test_whisper_down_audio_model_answers(self):
        result, _ = self.run_with({"language": "ml", "text": "കഴിഞ്ഞ മാസം"}, None)
        self.assertEqual(result, {"text": "കഴിഞ്ഞ മാസം", "language": "ml"})

    def test_both_down(self):
        result, _ = self.run_with(None, None)
        self.assertIsNone(result)

    def test_wrong_script_everywhere_asks_audio_model_again(self):
        # Seen live: Gemini's text dropped (broken JSON), Whisper forced to Malayalam wrote Gurmukhi.
        heard = [{"language": "ml", "text": ""}, {"language": "ml", "text": "കഴിഞ്ഞ മാസം"}]
        with mock.patch.object(stt, "_whisper", side_effect=[{"text": "Kalinja masam", "language": "croatian"},
                                                             {"text": "ਕਲੀਨ੍ਯ ਮਾਸਂ", "language": "malayalam"}]), \
                mock.patch.object(stt, "_hear", side_effect=heard):
            result = stt.transcribe(b"x")
        self.assertEqual(result, {"text": "കഴിഞ്ഞ മാസം", "language": "ml"})

    def test_broken_json_keeps_language(self):
        # Seen live for Malayalam: a cut-short \u escape broke the JSON.
        raw = '{"language": "ml", "text": "\\u0d15\\u0d34 \\u0d\\u0d3e\\u0d38\\u0d02"}'
        self.assertEqual(stt._parse_heard(raw), {"language": "ml", "text": ""})
        self.assertEqual(stt._parse_heard('{"language": "te", "text": "గత నెల"}'),
                         {"language": "te", "text": "గత నెల"})
        self.assertIsNone(stt._parse_heard("sorry"))
        self.assertIsNone(stt._parse_heard(None))

    def test_local_model_text_first_for_indian_language(self):
        self.local.return_value = "కాశీలో ఎన్ని మీటర్ల సాట్ ఇంకా పెండింగ్లో ఉంది"
        result, calls = self.run_with({"language": "te", "text": "Kasi lo enni meters"},
                                      {"text": "కాసిలో ఎన్ని మేటర్ల", "language": "Telugu"})
        self.assertEqual(result, {"text": "కాశీలో ఎన్ని మీటర్ల సాట్ ఇంకా పెండింగ్లో ఉంది", "language": "te"})
        self.assertEqual(self.local.call_args.args[3], "te")
        self.assertEqual(calls, [None])

    def test_local_model_down_falls_back(self):
        self.local.return_value = ""
        result, _ = self.run_with({"language": "gu", "text": "કાશી જોનમાં કેટલી ફરિયાદો બાકી છે?"},
                                  {"text": "x", "language": "Hindi"})
        self.assertEqual(result, {"text": "કાશી જોનમાં કેટલી ફરિયાદો બાકી છે?", "language": "gu"})

    def test_local_model_skipped_for_english_and_when_off(self):
        with mock.patch.object(stt.config, "LOCAL_STT_URL", "http://127.0.0.1:9"),                 mock.patch.object(stt._LOCAL_SESSION, "post") as post:
            self.assertEqual(_REAL_LOCAL(b"x", "q.wav", "audio/wav", "en"), "")
            post.assert_not_called()
        with mock.patch.object(stt.config, "LOCAL_STT_URL", ""), mock.patch.object(stt._LOCAL_SESSION, "post") as post:
            self.assertEqual(_REAL_LOCAL(b"x", "q.wav", "audio/wav", "hi"), "")
            post.assert_not_called()
        with mock.patch.object(stt.config, "LOCAL_STT_URL", "http://127.0.0.1:9"),                 mock.patch.object(stt._LOCAL_SESSION, "post", side_effect=stt.requests.ConnectionError("down")):
            self.assertEqual(_REAL_LOCAL(b"x", "q.wav", "audio/wav", "hi"), "")

    def test_in_script(self):
        self.assertTrue(stt.in_script("Show pending complaints in Kashi zone.", "en"))
        self.assertTrue(stt.in_script("काशी जोन में pending कितनी हैं?", "hi"))
        self.assertFalse(stt.in_script("pichle mahine kitne meter", "hi"))
        self.assertFalse(stt.in_script("काशी जोन मा केटली", "gu"))


if __name__ == "__main__":
    unittest.main()
