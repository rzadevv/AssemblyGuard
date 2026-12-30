# Results

Notes on the experiments, in the order they were done. Everything is simulated.

A part is completed if the robot says "done" and the plug then holds a 10 N pull. A false "done" means the robot says
"done" but the plug does not hold.

Normal error means the robot is typically wrong by 0.8 mm in each sideways direction and by 0.7 degrees in twist.
Doubled error is twice that. These sizes are chosen, not measured.

## 1. First policy

The first policy copied a simple script and had no camera. With normal error it completed 96.7% of 1,000 parts, and the
script 95.0%. With doubled error both were much worse: 61.1% and 55.0%.

To find the reason, 400 parts were run again with some of the errors set back to normal:

| Set back to normal | Completed |
|---|---:|
| Nothing | 64.8% |
| Tilt and depth | 66.0% |
| Sideways | 77.8% |
| Twist | 81.5% |
| Sideways and twist | 96.2% |

Twist matters most. The script never turned the plug, so the policy could not learn it.

## 2. Fixing it

Six policies were trained for each change and tested on the same 1,000 parts with doubled error.

| Change | Completed (mean of six) |
|---|---:|
| None | 60.3% |
| Three times as many demonstrations | 60.7% |
| Softer wrist | 62.5% |
| Demonstrations with doubled error | 63.9% |
| Wider search | 76.3% |
| Turning the plug | 76.6% |
| Turning and wider search | **88.0%** |

More demonstrations of the same kind did not help. Showing the missing motion did.

Before the training, the gain of each change was predicted from tests like the one in part 1. The prediction named the
right change, but its numbers were not better than simple guesses.

## 3. Practice against a tuned script

The policy then practised with PPO. For a fair comparison, twelve numbers of the script were tuned too.

**Round one.** The script won, 97.4% to 94.2%. In 2.8% of the parts the policy pushed too hard when the latch
snapped, and the force limit stopped it although the plug was already in.

**Round two.** The policy got a push limit, learned from the tuned script and practised twice as long. The test used
10,000 new parts with doubled error:

| | Completed | False "done" |
|---|---:|---:|
| Before practice | 96.1, 96.3, 96.6% | 1.1% |
| **After practice** | **98.8, 98.2, 98.8%** | 0.7% |
| Tuned script | 98.5% | 0.5% |

The three numbers are three training runs. Practice helped by 2.25 points (97.5% interval 1.95 to 2.56). Against the
script the difference is 0.10 points (-0.20 to 0.41), so they are level.

![The same part with the first policy, which runs out of time, and with the policy after practice, which plugs it in.](figures/connector-before-after.gif)

*The first test part that the first policy misses. [Video of the first 16 test
parts](figures/connector-first-16.mp4)*

Other conditions, with 2,000 parts each. The last five use doubled error, and neither side was trained or tuned for
them.

| Condition | Before | After | Tuned script |
|---|---:|---:|---:|
| Normal error | 99.6% | 99.8% | 99.8% |
| Tripled error | 81.8% | 88.4% | 86.1% |
| 1.5 times the friction | 90.9% | 94.1% | 88.4% |
| 0.6 of the clearance | 88.4% | 94.8% | 93.2% |
| Signals 50 ms late | 87.4% | 95.3% | 96.9% |
| Force sensor with an offset | 94.4% | 94.9% | 98.0% |
| Half the time step | 96.2% | 98.8% | 98.3% |

The policy is better with more friction and a tighter fit. The script is better with bad sensor signals. This
comparison was not planned before the test. With more friction the script often hits the force limit when the plug is
already in, so its result there looks worse than it is.

![Completed parts against the size of the error, for the first policy, the policy after practice and the tuned script.](figures/connector-errors.svg)

## 4. Adding the camera

Now the robot knows the socket only to within 6 mm sideways, 3 mm in height and 6 degrees. It takes three pictures,
moves over the socket and plugs in. "New looks" are pictures with stripes, hard light and shine that were not in the
training. Each kind has 2,000 new parts.

| Camera | Training looks: straight | script | policy | New looks: straight | script | policy |
|---|---:|---:|---:|---:|---:|---:|
| None | 3.6% | 54.1% | 63.9% | 3.6% | 54.1% | 63.9% |
| Fitting known edges, no learning | 85.1% | 99.0% | 99.6% | 77.8% | 96.1% | 97.5% |
| Network, plug not in the picture | 98.8% | 99.9% | 99.9% | 95.1% | 99.5% | 99.9% |
| **Network, plug in the picture** | 99.7% | 100.0% | **99.95%** | 97.3% | 99.6% | **99.85%** |

"Straight" pushes down without searching. The network rows are averages of three networks.

With new looks, touch adds 2.6 points (97.5% interval 1.9 to 3.2). With the training looks it adds only 0.3. The tuned
script is as good as the policy here, so what helps is the search, not that it is learned.

![Completed parts against the error left after looking, for the policy, the script and pushing straight.](figures/connector-camera-errors.svg)

Pushing straight works up to about 1.5 mm of error. Between 1.5 and 2 mm it gets 63.3%, above 2.5 mm nothing.

## 5. A better script

The tuned script failed in two ways. It gave up while the plug was still turning into the opening, and it trusted the
estimated height of the socket too much. So two rules were added (`--fix patient`): wait while the plug turns, and
measure the depth from the first contact.

Then five new policies learned from the new script. They are compared with five old ones, the three from part 3 and two
more. The test used 10,000 new parts with doubled error and 4,000 with tripled error.

| | Doubled: completed | false "done" | Tripled: completed | false "done" |
|---|---:|---:|---:|---:|
| Tuned script | 98.4% | 0.5% | 85.3% | 3.7% |
| **New script** | 98.4% | 0.4% | **89.9%** | 3.2% |
| Old policies, mean of five | 98.5% | 0.7% | 87.6% | 4.4% |
| New policies, mean of five | 98.2% | 1.0% | 89.2% | 5.3% |

- The new script is clearly better with tripled error (4.6 points, 97.5% interval 3.8 to 5.4). With doubled error it is
  the same, although a smaller test before had looked better.
- The new policies are a bit better with tripled error (1.6 points, 1.0 to 2.2), but they say "done" wrongly more
  often. With doubled error they are 0.3 points worse.
- The new policies are not better than the new script.
- Before practice the new policies were 5.7 points ahead with tripled error. After practice it was only 2.0, on the same
  2,000 parts.
- The new script still has a problem. Sometimes it lifts a plug that is already in. With normal error it lost 8 of 2,000
  parts this way (99.5% against 99.9%).

Five policies per group are not many, so this does not show that a better teacher always helps. The old policies also
learned from an earlier script with other numbers, so it is not clear if the numbers or the two rules made the
difference.

## Mistakes on the way

- The pictures without the plug still showed a small marker at the plug tip. Those results were thrown away and the
  networks trained again.
- The edge fitting had a coordinate error of about 0.35 mm. It was fixed before the final test.

## Sources

- [ResiP](https://arxiv.org/abs/2407.16677): PPO corrections on top of a copied policy.
- [Haugaard et al. 2020](https://proceedings.mlr.press/v155/haugaard21a/haugaard21a.pdf): plug and hole in one picture.
- [Schoettler et al. 2020](https://arxiv.org/abs/2004.14404): a learned policy against a spiral search.
