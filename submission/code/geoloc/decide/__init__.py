"""Answer / no-match decision (online step 6).

The expected-score rule E = 8 P(<100) + 4 P(100-250) + 2 P(250-500) - 4 P(>500) (weights
from config `scoring`), answering when E > decide.min_expected_score; per-group availability
floors (scoring.min_answer_rate); a logged reason per image; the output rows. See decide.py.
"""
