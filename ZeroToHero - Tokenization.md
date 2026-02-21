Lecture about Tokenization

* A lot of weirdness with LLMs can be traced back to tokenization  
* For example, GPT 2 was worse at non English languages. This was because of its tokenizer \- whereas english tokens were generally longer, non English languages were split up much more (each token was generally shorter). This means that in the attention head to understand the same concept it had to go through more tokens, so it effectively understood less of a sequence length compared to that same concept in English  
* Same problem with coding \- GPT 2 tokenizer had a lot of spaces for python code (because python has a lot of indentation). This lead to a lot more tokens (each space was being counted as a token) and the attention heads could pay less attention overall to the code because of the token bloat.  
* So in both of these cases in future tokenizers, they increased the number of tokens (e.g. longer tokens for non english words or multiple spaces) \- Note: more tokens in a tokenizer isn't strictly better though \- remember this would increase the embeddings table where we convert english to vectors representing the meaning of the tokens, and this will effect the softmax at the end of the attention blocks where we need to predict the next token. There seem to be a sweet spot on the number of tokens

Alright so how do we go about this tokenization business?

* Can we use the unicode format? There are too many unicode points \- there are around 150K code points. Also unicode standard keeps changing  
* How about encodings like UTF-8, UTF-16, and UTF-32. These are how we can translate unicode into binary. UTF \- 8 is the most common \- it translates into 1 \- 4 bytes  
* Lets use the Byte Pair encoding algorithm\!

Byte pair encoding algorithm:

* Find the “byte pair” that occurs most often, and replace it by a byte that is not used in the data  
* Repeat the process, until the data cannot be compressed further  
* This is what we do too, we start with bytes from UTF-8 encoding. Then we iteratively run the Byte pair encoding algorithm, trying to find the most common byte pairs and mint new tokens for them until we cannot compress our string further

Here is the code to implement the byte pair encoding algo:  
def get\_stats(ids):  
   counts \= {}  
   for pair in zip(ids, ids\[1:\]):  
       counts\[pair\] \= counts.get(pair, 0) \+ 1  
   return counts

def merge(ids, pair, idx):  
 newids \= \[\]  
 i \= 0  
 while i \< len(ids):  
   if i \< len(ids) \- 1 and ids\[i\] \== pair\[0\] and ids\[i+1\] \== pair\[1\]:  
     newids.append(idx)  
     i \+= 2  
   else:  
     newids.append(ids\[i\])  
     i \+= 1  
 return newids

\# \---  
vocab\_size \= 276 \# the desired final vocabulary size  
num\_merges \= vocab\_size \- 256  
ids \= list(tokens) \# copy so we don't destroy the original list

merges \= {} \# (int, int) \-\> int  
for i in range(num\_merges):  
 stats \= get\_stats(ids)  
 pair \= max(stats, key=stats.get)  
 idx \= 256 \+ i  
 print(f"merging {pair} into a new token {idx}")  
 ids \= merge(ids, pair, idx)  
 merges\[pair\] \= idx

* When “Training” the tokenizer, you can have different training datasets \- you might want certain mixture of languages (not just all English, but other languages too, even if it doesnt occur too much in the training set of the LLM)  
* So intuitively \- suppose you have a bunch of Hindi data in your training dataset for the tokenizer. Then there will be more merges of bytes from Hindi encodings. Then hindi will have shorter sequences \- then it will be beneficial for the attention head (because there is a little context length in the token space for the attention head)

Now given a trained tokenizer how do we do our encoding and decoding?

vocab \= {idx: bytes(\[idx\]) for idx in range(256)}  
for (p0, p1), idx in merges.items():  
   vocab\[idx\] \= vocab\[p0\] \+ vocab\[p1\]

def decode(ids):  
 \# given ids (list of integers), return Python string  
 tokens \= b"".join(vocab\[idx\] for idx in ids)  
 text \= tokens.decode("utf-8", errors="replace")  
 return text

print(decode(\[128\]))

* Some notes: when doing for (p0, p1), idx in merges.items():, we need to make sure that the order of merges.items() is the order in which we inserted it into the hashmap \- why do we need this? \- if we iterate the merges dictionary in any random order we might get two symbols for whom there is no definition in the vocab dictionary yet. Luckily with modern python this ordering is guaranteed to be the case.  
* Additionally here \-  text \= tokens.decode("utf-8", errors="replace")- we might have the errors=”replace” option. This is because if we didnt have this then the large language model can split out some byte sequence that could have be defined in our vocab but not be valid UTF 8\. By default this error= parameter is set to strict, but we can set it to replace to bypass this error and be less strict about UTF-8

Here is the encoding implementation:  
def encode(text):  
 \# given a string, return list of integers (the tokens)  
 tokens \= list(text.encode("utf-8"))  
 while len(tokens) \>= 2:  
   stats \= get\_stats(tokens)  
   pair \= min(stats, key=lambda p: merges.get(p, float("inf")))  
   if pair not in merges:  
     break \# nothing else can be merged  
   idx \= merges\[pair\]  
   tokens \= merge(tokens, pair, idx)  
 return tokens

print(encode(""))

Lets look at state of the art tokenizers and see what else they are doing

* We found the following from GPT 2’s [encoder.py](http://encoder.py) file:

gpt2pat \= re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?\[^\\s\\p{L}\\p{N}\]+|\\s+(?\!\\S)|\\s+""")

* This will basically make sure you dont ever merge certain parts  
* E.g. if you feed in Hello've world123 how's are you\!\!\!? You get \['Hello', "'ve", ' world', '123', ' how', "'s", ' are', ' you', '\!\!\!?'\] \- you will never be able to merge 'Hello' with 've. Essentially the researchers used some human language heuristics and they wanted to enforce it on the language model

TikToken official tokenizer library from openAI

* Not training for tokenization but inference for tokenization

[encoder.py](http://encoder.py) from OpenAI’s file

* Encoder.json \- this is equivalent to our vocab from above  
* Vocab.bpe \- this is our merges dictionary from above  
* This is helpful, as it tells us that to fully represent a tokenizer we just need these two objects

Special tokens

* We can introduce these to create special structure for our token streams  
* Encoder.json \- length of this is 50257 \= 256 raw byte tokens, 50K merges, and 1 special token. This token is used to delimit documents from each other for the language model  
* These special tokens are outside the typical algorithm of byte pair encoding  
* These tokens are use a lot especially for the fine tuning stages \- we would want to delimit entire conversations

Sentence piece:

* Commonly used because unlike tiktoken it can efficiently train and inference BPE tokenizers \- used in Llama and Mistral series  
* Also unlike tiktoken (which converts text to utf-8 and then to BPEs), sentencepiece works directly on unicode points, and falls back to utf 8 for rare codepoints 

So how does tokenization affect our gpt we developed in the last blog post?

* Well, for one, the vocab size is called two main times in the gpt file \- once to initialize the embeddings table (the shape is voxav\_size x n\_embd) and the second time is the lm\_head the goes at the very end of all of the decoder blocks when we are outputting the predicted next token (the shape for that tensor is n\_embd x vocab\_size)  
* In SOTA models it is generally high 10K or 100K for vocab\_size (set empirically)  
* What if we want to take a pretrained model and extend the vocab size \- this is done pretty often, for example if we want to fine tune the model \- well like mentioned before we just need to resize the embeddings table, resize the linear layer tensor \- pretty mild model surgeries  
* Adding new tokens doesnt just help when you want to change the model after pretraining to act like a chatbot in finetuning, you can also finetune with new tokens for some cool affects \- for example there is a paper [https://arxiv.org/abs/2304.08467](https://arxiv.org/abs/2304.08467) where add new “gist tokens”, do the corresponding mild model surgery (reshaping the embeddings table and last linear head), they freeze the existing weights and just train the new weights such the “gist” token acts like a replacement to the original long prompt \- it compresses the prompt with just one new token

How do you process not just text into transformers but other modalities like images and videos into transformers?

* For different modalities, do you have to change the model internally? The field kind of converged to no as an answer. You don't need to change the model internally, all you have to change is the tokenization of the input.


Now that we have a good understanding of the tokenization process, why do the following phenomena happen?:

* \- Why can't LLM spell words? \*\*Tokenization\*\*. \- its because sometimes words are grouped into a single token, and remember the basic unit of transformer (the basic unit of the attention inside) is on tokens. The transformer is really good at finding patterns between tokens, but if we ask it to spell a word that is comprised of very large tokens (or the word itself is a single token) it wont be very good at it\! It doesnt know that patterns within itself   
* \- Why can't LLM do super simple string processing tasks like reversing a string? \*\*Tokenization\*\*.  
  * Same reason as above, it doesnt have knowledge about the patterns within a token (the token’s spelling is an ordering of the characters internally, which is what I am calling an example of a pattern here)  
* \- Why is LLM worse at non-English languages (e.g. Japanese)? \*\*Tokenization\*\*.  
  * We covered this earlier, but part of the problem with non english is that these model providers have less model training data for these languages. But also the tokenization for non english is not that efficient. They sometimes have less non english data for the tokenization training, which leads to less merges for the non english language’s bytes, which leads to more tokens for the non english section, which leads to worse performance as the attention head has a reason across a broader token length for the language  
* \- Why is LLM bad at simple arithmetic? \*\*Tokenization\*\*.  
  * Because sometimes multiple numbers are represented together in a token, or sometimes they are represented separately , depending on whatever number tokens happened to merged in the BPE algorithm  
  * Llama 2 models on the other hand represent each number with a separate token, and I suspect their algebra performance would be much better  
* \- Why did GPT-2 have more than necessary trouble coding in Python? \*\*Tokenization\*\*.  
  * Part of the problem is the model training itself leads to weakness in coding, but part of this was also tokenization.  Encoding efficiency for handing spaces (which there are a lot of in Python) was terrible. There are a lot of spaces in python, and again the same reasoning goes that because there are more tokens because of lower token efficiency, the model is worse with this type of task (coding)  
* \- Why did my LLM abruptly halt when it sees the string "\<|endoftext|\>"? \*\*Tokenization\*\*.  
  * This doesnt work anymore, but it was because they were letting user inputted tokens be treated as special tokens if it really was a special token. The model essentially thought this was an actual special token, and acted as expected if it saw a special token in any other scenario \- it stopped. This is a security hazard because users can take advantage of this behavior \- ideally openAI should be parsing this differently because special tokens can never be inputted by the user  
* \- What is this weird warning I get about a "trailing whitespace"? \*\*Tokenization\*\*.  
  * Because generally spaces are part of the first token that will be outputted, but by you as the user adding a trailing space at the end of your prompt, the model cannot predict the next token starting with a space. The model has seen very little of a singular space (generally the space is part of other word’s token), so we are out of distribution, model performance can degrade  
* \- Why the LLM break if I ask it about "SolidGoldMagikarp"? \*\*Tokenization\*\*.  
  * So it turns out the training set for tokenization was much different than the training set for the actual model training. It seems that there was a lot of reddit data in the tokenization data, and specifically there was a reddit user r/SolidGoldMagikarp who posted a lot. As the BPE algorithm went on with this data, the UTF-8 bytes kept getting clustered, such in a huge vocab size, this reddit user got his own token. It turns out this user though was never mentioned in the training dataset, so the embedding table for this token was never updated in the forward and backward passes to this model. Essentially then at test time when you say “SolidGoldMagikarp”, the model plucks out this untrained vector, puts this into the language model, and you get undefined behavior.  
* \- Why should I prefer to use YAML over JSON with LLMs? \*\*Tokenization\*\*.  
  * Certain languages or formats should be preferred \- in the above example YAML is a lot more efficient with tokens (longer tokens). This leads to increased performance because of the aforementioned concept \- longer tokens \- less tokens, better attention, better performance.  
  * In many ways we are paying with respect to tokens \- we are paying in dollars but also with content size. We should prefer to use YAML. In general this shows us that it pays to be informed about token density for formats and languages.

The fundamental problem is that the smallest unit the LLMs receive are tokens, not characters in the way we see them. This can lead to unintended consequences \- such as the above examples. Nonetheless, it's pretty fun to mess around with these.

