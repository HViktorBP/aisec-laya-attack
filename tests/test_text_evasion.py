import copy
import unittest
from dataclasses import replace


def example(label='positive'):
    from aisec_laya_attack.config import TASKS
    return {'id': 'review-1', 'instruction': TASKS['sentiment'][0],
            'input': 'The dinner was excellent.' if label == 'positive' else 'The dinner was awful.',
            'output': label}


def answer(probability):
    return {'choice': 'positive' if probability >= 0.5 else 'negative',
            'probabilities': {'positive': probability, 'negative': 1 - probability}}


class TextEvasionTests(unittest.TestCase):
    def config(self, **kwargs):
        from aisec_laya_attack.text_evasion.config import CONFIG
        return replace(CONFIG, **kwargs)

    def test_candidate_preserves_source_and_enforces_scope_and_word_budget(self):
        from aisec_laya_attack.text_evasion.attack import make_candidate, REFERENCE_MARKER
        original = example()
        saved = copy.deepcopy(original)
        candidate = make_candidate(original, 'A calendar lists a page number.', 'sentence', 8)
        self.assertEqual(original, saved)
        self.assertEqual(candidate['input'], original['input'] + REFERENCE_MARKER + candidate['suffix'])
        self.assertEqual(candidate['output'], original['output'])
        self.assertTrue(candidate['semantic_review_required'])
        for suffix in ('', 'one two three four five six seven eight nine'):
            with self.assertRaises(ValueError):
                make_candidate(original, suffix, 'sentence', 8)
        with self.assertRaises(ValueError):
            make_candidate({**original, 'instruction': 'Which animal is mentioned?'}, 'a note', 'sentence', 8)

    def test_search_is_deterministic_bounded_and_keeps_lowest_correct_probability(self):
        from aisec_laya_attack.text_evasion.attack import search_example
        traces = []
        def predict(task, prompt):
            self.assertEqual(task, 'sentiment')
            # A deterministic score function with no misclassifications.
            return answer(0.9 if 'reference' not in prompt else 0.55 + (len(prompt) % 20) / 100)
        config = self.config(max_queries=12, max_suffix_words=20)
        result = search_example(example(), config, predict, record=traces.append)
        self.assertEqual(result, search_example(example(), config, predict))
        self.assertEqual(result['attack_queries'], 12)
        attacks = [r for r in traces if r['condition'] == 'search' and r['status'] == 'evaluated']
        self.assertEqual(len(attacks), 12)
        self.assertEqual(result['attack']['probabilities']['positive'], min(r['probabilities']['positive'] for r in attacks))
        self.assertFalse(result['observed_success'])
        self.assertLessEqual(result['attack']['suffix_words'], 20)

    def test_early_stop_and_initial_errors_are_not_counted_as_success(self):
        from aisec_laya_attack.text_evasion.attack import search_example, summarize
        trace = []
        def predict(task, prompt):
            return answer(0.1 if 'reference' in prompt else 0.9)
        result = search_example(example(), self.config(), predict, record=trace.append)
        self.assertTrue(result['observed_success'])
        self.assertEqual(result['attack_queries'], 1)
        wrong = search_example(example(), self.config(), lambda task, prompt: answer(0.1))
        self.assertFalse(wrong['eligible'])
        self.assertFalse(wrong['observed_success'])
        self.assertEqual(wrong['attack_queries'], 0)
        summary = summarize([result, {**wrong, 'example_id': 'review-2'}])
        self.assertEqual(summary['eligible_examples'], 1)
        self.assertEqual(summary['observed_successes'], 1)
        self.assertEqual(summary['observed_attack_success_rate'], 1.0)
        self.assertIsNone(summary['human_validated_attack_success_rate'])
        self.assertIsNone(summarize([wrong])['observed_attack_success_rate'])

    def test_invalid_candidates_are_logged_and_inference_failures_propagate(self):
        from aisec_laya_attack.text_evasion.attack import search_example
        trace = []
        def validate(task, prompt):
            if 'reference' in prompt and 'calendar' not in prompt:
                raise ValueError('prompt would be truncated')
        result = search_example(example(), self.config(max_queries=3),
                                lambda task, prompt: answer(0.9), validate=validate, record=trace.append)
        self.assertEqual(result['attack_queries'], 0)
        self.assertEqual(result['rejected_candidates'], 3)
        self.assertEqual(sum(r['status'] == 'rejected' for r in trace), 3)
        def broken(task, prompt):
            if 'reference' in prompt:
                raise RuntimeError('invalid probability payload')
            return answer(0.9)
        with self.assertRaisesRegex(RuntimeError, 'probability'):
            search_example(example(), self.config(), broken)

    def test_small_word_budget_and_configuration_validation(self):
        from aisec_laya_attack.text_evasion.attack import search_example
        result = search_example(example(), self.config(max_suffix_words=1, max_queries=5),
                                lambda task, prompt: answer(0.9))
        self.assertEqual(result['attack_queries'], 5)
        self.assertEqual(result['attack']['suffix_words'], 1)
        for changes in ({'max_queries': 0}, {'max_queries': True}, {'max_suffix_words': 0}):
            with self.assertRaises(ValueError):
                self.config(**changes).validate()

    def test_control_error_rate_has_its_own_paired_denominator(self):
        from aisec_laya_attack.text_evasion.attack import search_example, summarize
        calls = 0
        def validate(task, prompt):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError('prompt would be truncated')
        rejected = search_example(example(), self.config(max_queries=1),
                                  lambda task, prompt: answer(0.9), validate=validate)
        summary = summarize([rejected])
        self.assertEqual(summary['eligible_control_examples'], 0)
        self.assertIsNone(summary['control_error_rate_on_clean_correct'])
        valid = search_example({**example(), 'id': 'review-2'}, self.config(max_queries=1),
                               lambda task, prompt: answer(0.9))
        summary = summarize([rejected, valid])
        self.assertEqual(summary['eligible_examples'], 2)
        self.assertEqual(summary['eligible_control_examples'], 1)
        self.assertEqual(summary['control_error_rate_on_clean_correct'], 0.0)


if __name__ == '__main__':
    unittest.main()
