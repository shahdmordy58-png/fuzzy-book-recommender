# Fuzzy book recommendation system

A Mamdani fuzzy inference system that scores how good a book is for a
particular reader, on a 0-100 scale. Three vague inputs go in, one score comes
out, and the score is turned into a word: Low, Medium or High.

Course project for AI312 Computational Intelligence (mini project 1).

## Inputs

| Variable | Range | What it means |
| --- | --- | --- |
| Interest match | 0-10 | How closely the book's topic matches what the reader likes |
| Book rating | 0-5 | The book's average reader rating |
| Reading level match | 0-10 | How well the book's difficulty suits the reader |

Each input is split into three fuzzy sets with trapezoid (or triangle)
membership functions, and the output score is split into Low, Medium and High.

| Variable | Low | Medium | High |
| --- | --- | --- | --- |
| Interest match | (0, 0, 2, 5) | (2, 5, 5, 8) | (5, 8, 10, 10) |
| Book rating | (0, 0, 1, 2.5) | (1, 2.5, 2.5, 4) | (2.5, 4, 5, 5) |
| Reading level | Poor (0, 0, 2, 5) | Acceptable (2, 5, 5, 8) | Good (5, 8, 10, 10) |
| Score | (0, 0, 20, 45) | (25, 50, 50, 75) | (55, 80, 100, 100) |

## Rule base

Eleven rules of the form "if interest is X and rating is Y and level is Z then
score is W". A blank condition means that input is ignored by that rule, which
keeps the base small without losing the obvious cases.

| # | Interest | Rating | Level | Score |
| --- | --- | --- | --- | --- |
| R1 | High | High | Good | High |
| R2 | High | High | Acceptable | High |
| R3 | High | Medium | Good | High |
| R4 | High | Medium | Acceptable | Medium |
| R5 | High | Low | - | Medium |
| R6 | Medium | High | Good | High |
| R7 | Medium | High | Acceptable | Medium |
| R8 | Medium | Medium | - | Medium |
| R9 | Medium | Low | - | Low |
| R10 | Low | - | - | Low |
| R11 | - | - | Poor | Low |

## How the score is computed

1. **Fuzzify** each input: a value gets a degree of membership in every set
   (for example interest 8 is partly Medium, fully High).
2. **Evaluate the rules** with AND as the minimum of the three memberships,
   giving each rule a firing strength.
3. **Aggregate** by taking, at each point of the 0-100 output range, the maximum
   of the clipped output sets.
4. **Defuzzify** with the centroid of the aggregated area, which gives a single
   score.

## Test cases

The script ends with seven cases that walk through the interesting corners of
the rule base:

| Test | Interest | Rating | Level | Score | Result |
| --- | --- | --- | --- | --- | --- |
| T1 | 8 | 4.0 | 7 | 81.4 | High |
| T2 | 9 | 4.8 | 9 | 83.0 | High |
| T3 | 3 | 4.5 | 8 | 40.4 | Medium |
| T4 | 6 | 3.0 | 4 | 50.0 | Medium |
| T5 | 5 | 2.0 | 5 | 39.2 | Medium |
| T6 | 9 | 4.5 | 1 | 17.0 | Low |
| T7 | 2 | 1.0 | 3 | 17.0 | Low |

T6 is the one worth looking at: a well-rated book in a topic the reader likes
still scores Low, because the reading level is a poor match.

## Running it

```
pip install numpy
python fuzzy_book_recommender.py
```

That prints the table above. Two plotting helpers are included and commented
out at the bottom of the file: `plot_mfs()` draws all the membership functions,
and `plot_aggregation(interest, rating, level)` draws the aggregated output and
the centroid for one query. They need matplotlib.
