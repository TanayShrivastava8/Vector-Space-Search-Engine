# 1st function The Normalizing Function
def normalize_text(str_in):
    """ The Function is supposed to clean the input given by the user input it has a lot of things to accomplish like 
    1st removing the punctuations 
    2nd lowercassing all the letters
    3rd sorting them into clean words
    """
    # 1st lets check the input
    if type(str_in) != str:
        raise TypeError("Input can only be string(s)")
    # Lets remove the punctuations 1st I will create a list of all the non text/number symbols
    punct = "!@#$%^&*()_+=-/|?.>:;,<']}{[`\\~"
    lst_punct = list(punct)
    lst_punct.append('"')

    # now lets create a clean string
    nopunct_txt = ""
    for i in str_in:
        if i not in lst_punct:
            nopunct_txt += i

    # I will turn all the strings in the input to lower case letters 
    lower_txt = nopunct_txt.lower()

    # Now lets split the input strings into a list of clean words
    list_txt = lower_txt.split()
    return list_txt


# 2nd Function  The Vocabulary Function


def build_vocabulary(docs):
    """ This function as its name suggests used to create a vocabulary for the search engine it has various finctions
    1st It will collect every unique word in a set
    2nd It will arrange the words in an alphabetical order
    3rd Every unique word will be added to the dictionary/vocabulary
    4th Every unique word will have its own unique value assigned to it ranging from 0 to n -1
    """
    # 1st Lets create an empty list to act as our vocabulary
    vocab = []
    
    # now lets build our vocabulary
    for i in docs:
        for k in i:
            if k not in vocab:
                vocab.append(k)

    # now lets sort it out
    vocab.sort()
    
    #Now lets convert our vocab list into a dictionary
    #1st creating an empty dictionary
    word_value = {}

    #time to update the dictionary
    count = 0
    for i in vocab:
        word_value[i] = count
        count += 1
    # Lets return it
    return word_value 

# 3rd fuction The Vectorizing Function

def vectorize(tokens, vocab):
    """ The function is to take the tokens(document) plot each word on the graph and assign its coordinate value to the word 
    1st it will create a list same length as vocabulary
    2nd it will compare vocab and tokens and find the common words between them
    3rd it shall calculate the value of each word and assign it to the list at the same index as it is in vocabulary 
    """
    # initialising an empty list
    vec = []

    #The core loop
    for i in vocab:
        vec.append(0.0)
    
    #protection against division by zero error
    if len(tokens) == 0:
        return vec

    # Adding the values
    for k in tokens:
        if k in vocab:
            vec[vocab[k]] += 1/len(tokens)

    # return the value
    return vec


# 4th Function The Dot Product Function

def dot_product(a, b):
    """ The function will take two documents a and b multiply the values of the words that are common,add those values and give me a sole number
    1st it will check whether their lengths are the same
    2nd it will multiply the values at the same index
    3rd add all those values together to return the dot product """

    # initiating an empty value
    val = 0.0

    #1st lets check whether a and b are same lengths
    if len(a) != len(b):
        raise ValueError("a and b must be the same length")

    # now multiplying the values of same index
    indx = 0
    for i in a:
        val += a[indx]*b[indx]
        indx += 1

    # returnin the value
    return val


# 5th Function The Euclidean Norm Function

def euclidean_norm(a):
    """ The Function takes a document and finds the magnitude of the vector of the function
    1st the function will multiply each value inside of a
    2nd it will then take its root """

    #initialize an empty value to make it easier
    val = 0.0

    # Now lets multiply 
    for i in a:
        val += (i)**2

    # now lets find the magnitude
    magnitude = val**(1/2)

    #return it
    return magnitude

# The Cosine Similarity Function 6

def cosine_similarity(a, b):
    """ This function calculates the cosine similarity using the functions 4 and 5 
    1st It shall use functions 4 and 5 to calculate the cosine similarity between the 2 vectors/documents
    2nd During the process it shall guard against division by zero
    3rd the value obtained must be strictly between 0 and 1"""

    # lets initialise the variables 
    mag_a = euclidean_norm(a)
    mag_b = euclidean_norm(b)
    dot_val = dot_product(a, b) 

     
    # Lets guard against division by zero
    if mag_a == 0:
        return 0.0
    if mag_b == 0:
        return 0.0

    # Calculate the value 
    cos_sim = dot_val/(mag_a*mag_b)

    #ensuring the value stays between 0 and 1
    if cos_sim > 1:
        return 1.0
    if cos_sim < 0:
        return 0.0

    return cos_sim   

# function 7 The Search Function

def search(query, corpus, min_score):
    """ THis function will take the text in and pass it through the 6 functions above it and generate the outcome in a sort of a tuple 
    1st It will take in string in the form of an input from the user
        1.1 It will reject non_strings or empty inputs
    2nd it will it will take the corpus normalise,vectorize and build vocabulary 
        2.1 if the corpus is empty the function will simple return []
    3rd It will normalize and vectorize the query
    4th it will find the cosine similarity between these 2 and store the tuple for each value for each corpus
    5th it will list the tuples according to the criteria i.e k
    """

    # Let's be done with the corpus 1st 
    # creating an empty list
    normal_lst = []

    #running the loop and normalizing the corpus
    for i in corpus:
        normal_txt = normalize_text(i)
        normal_lst.append(normal_txt)

    # Builing the vocabulary
    vocabulary = build_vocabulary(normal_lst)
    
    # Lets move on to the query 
    normal_query = normalize_text(query)

    # Vectorizing the query
    query_vector = vectorize(normal_query, vocabulary)

    # Now finding out the cosine similarity
    # empty list 
    lst = []
    new_lst = []
    doc_id = 0  
    for i in normal_lst:
        doc_id += 1
        doc_vector = vectorize(i, vocabulary)
        cosine_sim = cosine_similarity(query_vector, doc_vector)
        if cosine_sim > min_score:
            cos_similar = -cosine_sim
            score = (cos_similar, doc_id)
            lst.append(score)
    lst.sort()
    for i in lst:
        tup2 = (i[1], -i[0])
        new_lst.append(tup2)
    return new_lst


if __name__ == "__main__":
    corpus = [
    "Reward hacking happens when a model exploits loopholes in its reward function instead of achieving the intended goal.",
    "Specification gaming occurs when an agent satisfies the written metric while violating the true human intent.",
    "Sycophancy is the failure mode where a language model agrees with a user even when the user is wrong.",
    "Mechanistic interpretability aims to reverse engineer neural network weights to understand how a model computes answers.",
    "Scalable oversight explores ways for humans to reliably evaluate and supervise AI systems smarter than them.",
    "Distribution shift causes a model to fail when test data differs from the training data distribution.",
    "Red teaming systematically tests a model with adversarial prompts to uncover unsafe behavior or failure modes.",
    "Cosine similarity measures the angle between two vectors in high dimensional space regardless of vector length.",
    "Bayes theorem updates the probability of a hypothesis as new evidence and data become available.",
    "A search engine using an inverted index avoids scanning every document in the corpus for each query.",
]




    while True:
        print("What do you want to search about ? ")
        query = input()
        strip = query.strip()
        user_query = strip.lower()
        if user_query == "exit":
            break
        result = search(user_query, corpus, 0.0)
        if result == []:
            print("No Matching Documents Found")
        else:
            rank = 1
            for marks in result:
                doc_id = marks[0]
                score = marks[1]
                print(f"#{rank} | Score: {score:.4f} | {corpus[doc_id - 1]}")
                rank += 1




