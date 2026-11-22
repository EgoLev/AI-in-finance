  # Course concepts used (HSG "AI in Finance", Deep Learning Essentials lecture)
  1. Financial data are different: low signal-to-noise (a model explaining 1 % of return variance can
     be valuable and is almost invisible in a loss curve), non-stationarity (relations fitted on one
     period need not hold later), scarcity (~250 trading days per year), dependence (n serially
     correlated observations carry far less information than n independent ones), and costs (a
     statistically significant signal can be worthless after transaction costs). Consequence: a real
     and a lucky signal look almost identical, so validation discipline matters more than in any
     other field.
  2. Validation discipline: parameters are learned on the training set, hyperparameters are chosen on
     a validation set, performance is measured once on the test set. Never shuffle time series;
     watch for leakage in normalisation and features.
  3. The learning rate is the most important hyperparameter. Too small: training never finishes;
     too large: it overshoots or diverges. Practical rule: tune it first, alone and coarsely on a log
     scale (1e-2, 1e-3, 1e-4), before anything else. Adam with 1e-3 is a starting point, not a tuned
     value. AdamW is Adam with correctly decoupled weight decay.
  4. Regularisation: weight decay (L2 penalty shrinking weights towards zero; sensible default 1e-4,
     range 1e-6 to 1e-2 for tabular financial data), dropout (0.1–0.2), early stopping (stop at the
     minimum of the validation curve — "the cheapest regulariser"), and ensembling (average models
     trained with different seeds).
  5. Tuning recipe: (1) baseline, e.g. a linear/ridge model on the same features; (2) check the
     pipeline — a network must be able to overfit a tiny sample, otherwise there is a bug;
     (3) tune the learning rate; (4) start with small capacity; (5) add regularisation and early
     stopping; (6) small random/grid search over the few hyperparameters that matter; (7) repeat
     with several seeds — if the ranking flips across seeds, the differences are noise; (8) evaluate
     on the test set once.
  6. Debugging order: check shapes and the loss at initialisation; overfit a tiny subset; compare
     with a trivial baseline; inspect loss curves before touching hyperparameters; fix seeds and
     check reproducibility. "A validation score that looks too good is a bug until proven otherwise."
  7. Saturating functions (sigmoid, tanh, softmax): gradients vanish for large inputs. This is the
     mechanism behind the T06 failure (static allocation near a softmax vertex).
  8. Sequence models: recurrent networks carry the history of past inputs in a hidden state updated
     at every step with the same weights, trained by backpropagation through time; the LSTM is the
     gated variant that handles longer dependencies. In the course's limit-order-book example, the
     sequence model is compared with logistic regression, logistic regression on moving-average
     features, and a flattened feed-forward network — the same structure as our model ladder.
     Where deep learning has clearly worked in finance, data are plentiful (high frequency) or can
     be simulated; our weekly allocation problem has neither, which is why the baselines matter.
