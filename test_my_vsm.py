import vsm_ir_engine

# These are the bugs I encountered when I was making this project

# Testing my Normalizing Function
clean = vsm_ir_engine.normalize_text("The 2nd Sem !!!!!!!! WILL Be MY ResEarch Sem!!!??>!")
assert clean == ['the', '2nd', 'sem', 'will', 'be', 'my', 'research', 'sem'], 'The normalization is not working properly'

empty = vsm_ir_engine.normalize_text("")
assert empty == [], 'The result must be an empty list, check the normalize function again'

# This one was a bit difficult tests whether the type error I raised works or not I think I will use this template once or twice more
got_type_error = False
try:
    vsm_ir_engine.normalize_text(["cat", "sat"])
except TypeError:
    got_type_error = True
assert got_type_error == True, 'Non-string input should raise TypeError'

# Testing the Vocabulary Function
vocab_1 = vsm_ir_engine.build_vocabulary([["AI", 'PYTHON'], ['PYTHON', 'PROJECT']])
assert vocab_1 == {'AI': 0, 'PROJECT': 1, 'PYTHON': 2}, 'build_vocabulary Function went wrong check again'

vocab_2 = vsm_ir_engine.build_vocabulary([['SON']])
assert vocab_2 == {'SON': 0}, "Something is wrong SON, check the 2nd function againSON"

# Testing the 3rd (vectorize)
# 10 cats catches both my old t-counter IndexError and '=' overwriting '+='
# Python adds 1/10 ten times to 0.9999999999999999, so check how close it is to 1.0
vec_cats = vsm_ir_engine.vectorize(['cat'] * 10, {'cat': 0})
gap_cats = abs(vec_cats[0] - 1.0)
assert len(vec_cats) == 1, 'vector length is wrong'
assert gap_cats < 0.00001, '10 cats should add up to 1.0, check += vs ='

vec_empty = vsm_ir_engine.vectorize([], {'': 0})
assert vec_empty == [0.0], 'Empty tokens should give a zero vector'

vec_unknown = vsm_ir_engine.vectorize(['cat', 'alien'], {'cat': 0, 'dog': 1})
assert vec_unknown == [0.5, 0.0], 'Unknown word should be ignored'

# Testing the 4th (dot_product)
dot_ans = vsm_ir_engine.dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
assert dot_ans == 32.0, 'dot_product gave wrong answer'

got_value_error = False
try:
    vsm_ir_engine.dot_product([1.0, 2.0], [1.0])
except ValueError:
    got_value_error = True
assert got_value_error == True, 'Different lengths should raise ValueError'

# Testing the 5th (euclidean_norm)
# 3 items catches my old val**(1/indx) root bug (2 items would hide it)
norm_3 = vsm_ir_engine.euclidean_norm([3.0, 4.0, 0.0])
assert norm_3 == 5.0, 'euclidean_norm should take square root, not length root'

norm_empty = vsm_ir_engine.euclidean_norm([])
assert norm_empty == 0.0, 'Empty vector norm should be 0.0'

# Testing the 6th (cosine_similarity)
sim_worked = vsm_ir_engine.cosine_similarity([1, 0, 0, 1, 0, 0, 0], [1, 0, 0, 1, 1, 1, 2])
gap_worked = abs(sim_worked - 0.5)
assert gap_worked < 0.00001, 'cosine_similarity failed worked example'

sim_zero_a = vsm_ir_engine.cosine_similarity([0.0, 0.0], [1.0, 2.0])
assert sim_zero_a == 0.0, 'Zero vector in a should return 0.0'

sim_zero_b = vsm_ir_engine.cosine_similarity([1.0, 2.0], [0.0, 0.0])
assert sim_zero_b == 0.0, 'Zero vector in b should return 0.0'

same_vec = [1/3, 1/3, 1/3]
sim_same = vsm_ir_engine.cosine_similarity(same_vec, same_vec)
assert sim_same >= 0.0, 'Score cannot be below 0.0'
assert sim_same <= 1.0, 'Score cannot go above 1.0'

# Testing the 7th (search)
test_corpus = ["cat sat on my lap", "the dog sat on the log"]

# catches my raw-string bug where 'mat' matched letters inside 'cat'
res_mat = vsm_ir_engine.search("mat", test_corpus, 0.0)
assert res_mat == [], 'mat is not in the corpus, should return []'

# checks doc 2 beats doc 1 and scores stay positive
res_sat = vsm_ir_engine.search("sat on the", test_corpus, 0.0)
assert len(res_sat) == 2, 'Both sentences should match sat on the'
first = res_sat[0]
second = res_sat[1]
assert first[0] == 2, 'Doc 2 should rank first'
assert second[0] == 1, 'Doc 1 should rank second'
assert first[1] > second[1], 'Higher score should be first'
assert second[1] > 0.0, 'Scores should be positive'

# catches my old min_score bug when score was flipped negative too early
res_high = vsm_ir_engine.search("dog", test_corpus, 0.9)
assert res_high == [], 'Nothing should pass min_score of 0.9'

print("All tests passed!")
