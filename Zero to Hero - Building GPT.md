In this lecture we will be going back and forth between the a codebase (in VS code where we incrementally build out a character level language model using transformers and google colab where we try to explain results easily)

* Attention is all you need \- paper that introduced the transformer architecture  
* We are going to train a transformer based language model that is character level  
  * Not on the entire internet, instead we will use tiny shakespeare

Tokenizer \+ train / val split

* Download tiny shakespeare  
* Get the unique characters in the dataset and sort (ordering is arbitrary)  
  * We see there are 65 characters  
* Create encoder and decoder  
  * Encoder goes from the character to the integer representation (0 \- 64\)  
  * Decoder goes from this integer representation back to the character  
* So now we can encode the entire tiny shakespeare dataset with our simple encoder  
* Lets use the first 90 percent of the data as our training dataset and the last 10 percent as our testing dataset  
  * Validation will help us see if our model is overfitting or not  
  * Overfitting is when the dataset is very good at predicting the data it was trained with but is not as good as generalizing to other contexts. Because we want our language model to not ONLY generate what it was given but improvise somewhat (e.g. start from whatever random text we feed it in the beginning) we should make sure it is not overfitting 

Data loader

* We dont feed the entire dataset to the transformer to train it  
  * That would be too computationally inefficient  
* Instead we feed it “blocks” of data  
* For example here is the first 9 characters of our data  
  * tensor(\[18, 47, 56, 57, 58,  1, 15, 47, 58\])  
* Here, there are several examples built	  
  * If you feed 18, you should get 47  
  * If you feed 18 and 47, you should get 57  
  * Etc.

when input is tensor(\[18\]) the target: 47  
when input is tensor(\[18, 47\]) the target: 56  
when input is tensor(\[18, 47, 56\]) the target: 57  
when input is tensor(\[18, 47, 56, 57\]) the target: 58  
when input is tensor(\[18, 47, 56, 57, 58\]) the target: 1  
when input is tensor(\[18, 47, 56, 57, 58,  1\]) the target: 15  
when input is tensor(\[18, 47, 56, 57, 58,  1, 15\]) the target: 47  
when input is tensor(\[18, 47, 56, 57, 58,  1, 15, 47\]) the target: 58

Here are the 8 examples hidden in a chunk of 9 characters  
Note: we do this “nested” example method not just for efficiency reasons (e.g. bc we already have the next tokens so why not). There is also some theoretical advantages to this \- this will make our model be able to predict the next token with as little as one token of context and as much as block size tokens of context. After we have block size amount of tokens we will need to start truncating the context amount

We’ve looked at the time dimension now. There is another dimension to think about \- the batch dimension.

Instead of just processing one chunk at a time, we would like to process multiple chunks at a time. This is done because GPUs are very good at parallel processing \- if we dont do this then it's essentially wasting compute that could have been used.

when input is \[24\] the target: 43  
when input is \[24, 43\] the target: 58  
when input is \[24, 43, 58\] the target: 5  
when input is \[24, 43, 58, 5\] the target: 57  
when input is \[24, 43, 58, 5, 57\] the target: 1  
when input is \[24, 43, 58, 5, 57, 1\] the target: 46  
when input is \[24, 43, 58, 5, 57, 1, 46\] the target: 43  
when input is \[24, 43, 58, 5, 57, 1, 46, 43\] the target: 39  
when input is \[44\] the target: 53  
when input is \[44, 53\] the target: 56  
when input is \[44, 53, 56\] the target: 1  
when input is \[44, 53, 56, 1\] the target: 58  
when input is \[44, 53, 56, 1, 58\] the target: 46  
when input is \[44, 53, 56, 1, 58, 46\] the target: 39  
when input is \[44, 53, 56, 1, 58, 46, 39\] the target: 58  
when input is \[44, 53, 56, 1, 58, 46, 39, 58\] the target: 1  
when input is \[52\] the target: 58  
when input is \[52, 58\] the target: 1  
when input is \[52, 58, 1\] the target: 58  
when input is \[52, 58, 1, 58\] the target: 46  
when input is \[52, 58, 1, 58, 46\] the target: 39  
when input is \[52, 58, 1, 58, 46, 39\] the target: 58  
when input is \[52, 58, 1, 58, 46, 39, 58\] the target: 1  
when input is \[52, 58, 1, 58, 46, 39, 58, 1\] the target: 46  
when input is \[25\] the target: 17  
when input is \[25, 17\] the target: 27  
when input is \[25, 17, 27\] the target: 10  
when input is \[25, 17, 27, 10\] the target: 0  
when input is \[25, 17, 27, 10, 0\] the target: 21  
when input is \[25, 17, 27, 10, 0, 21\] the target: 1  
when input is \[25, 17, 27, 10, 0, 21, 1\] the target: 54  
when input is \[25, 17, 27, 10, 0, 21, 1, 54\] the target: 39  
Start with modeling

Simplest neural network \- bigram language model

* One character predicts the next character  
* Forward pass is essentially just plucking the associated rows out of the embeddings table  
* To evaluate, we will use the negative log likelihood loss function, also known as F.cross\_entropy()  
* We can also generate \- right now the output is random  
* The weights are random right now but let's train this network\!  
* Lets use the Adam optimizer (instead of the SGD we were using in previous blog posts)

Here is the code for this:

import torch  
import torch.nn as nn  
from torch.nn import functional as F  
torch.manual\_seed(1337)

class BigramLanguageModel(nn.Module):

   def \_\_init\_\_(self, vocab\_size):  
       super().\_\_init\_\_()  
       \# each token directly reads off the logits for the next token from a lookup table  
       self.token\_embedding\_table \= nn.Embedding(vocab\_size, vocab\_size)

   def forward(self, idx, targets\=None):  
       \# idx and targets are both (B,T) tensor of integers  
       logits \= self.token\_embedding\_table(idx) \# (B,T,C)

       if targets is None:  
         loss \= None  
       else:  
         B, T, C \= logits.shape  
         logits \= logits.view(B\*T, C)  
         targets \= targets.view(B\*T)  
         loss \= F.cross\_entropy(logits, targets)

       return logits, loss

   def generate(self, idx, max\_new\_tokens):  
       \# idx is (B, T) array of indices in the current context  
       for \_ in range(max\_new\_tokens):  
           \# get the predictions  
           logits, loss \= self(idx)  
           \# focus only on the last time step  
           logits \= logits\[:, \-1, :\] \# becomes (B, C)  
           \# apply softmax to get probabilities  
           probs \= F.softmax(logits, dim=\-1) \# (B, C)  
           \# sample from the distribution  
           idx\_next \= torch.multinomial(probs, num\_samples=1) \# (B, 1\)  
           \# append sampled index to the running sequence  
           idx \= torch.cat((idx, idx\_next), dim=1) \# (B, T+1)  
       return idx

m \= BigramLanguageModel(vocab\_size)  
logits, loss \= m(xb, yb)  
print(logits.shape)  
print(loss)

idx \= torch.zeros((1, 1), dtype=torch.long)  
print(decode(m.generate(idx, max\_new\_tokens=100)\[0\].tolist()))

**Output for random weights:**

torch.Size(\[32, 65\])  
tensor(4.8786, grad\_fn=\<NllLossBackward0\>)

SKIcLT;AcELMoTbvZv C?nq-QE33:CJqkOKH-q;:la\!oiywkHjgChzbQ?u\!3bLIgwevmyFJGUGp  
wnYWmnxKWWev-tDqXErVKLgJ  
   
\[62\]  
0s

optimizer \= torch.optim.AdamW(m.parameters(), lr=1e-3)

batch\_size \= 32  
for steps in range(20000): \# increase number of steps for good results...

   \# sample a batch of data  
   xb, yb \= get\_batch('train')

   \# evaluate the loss  
   logits, loss \= m(xb, yb)  
   optimizer.zero\_grad(set\_to\_none=True)  
   loss.backward()  
   optimizer.step()

print(loss.item())

output:  
**2.576992988586426**

print(decode(m.generate(idx, max\_new\_tokens=400)\[0\].tolist()))

Output:

IUS: plllyss,  
BOricand t me kusotenthayorieanatin inou idis ne horsercoownd  
ORGunde ll mugl wrg g be, to fr t athame-he's h f we frs it tepodestha wird ad s; belesuin byes mb. Ond tand m:  
Wed toshoths 'd ath\! s pouthas COPrgoomur d y; withefeloulorneey mya chile.  
SThyof wiorimy heig, ond watomow b,  
CKitounghat Isouce t gfonyome,  
FFoul hacyerrabayo  
As censtharyoty, myof n, moo doy Bofofoye athar bu

reasonable , ish….

Almost ready for transformers

* Previously only one character was informing the prediction of the next character  
* What we want: in a sequence length at the t’th token, we want the t’th token to have some information about t, t-i, etc.  
* A simple way to implement this is to average the embeddings of all the tokens from t’th token to the 0’th token  
* Here is how you can implement this:

\# consider the following toy example:

torch.manual\_seed(1337)  
B,T,C \= 4,8,2 \# batch, time, channels  
x \= torch.randn(B,T,C)  
X.shape

Output:

torch.Size(\[4, 8, 2\])

\# We want x\[b,t\] \= mean\_{i\<=t} x\[b,i\]  
xbow \= torch.zeros((B,T,C))  
for b in range(B):  
   for t in range(T):  
       xprev \= x\[b,:t+1\] \# (t,C)  
       xbow\[b,t\] \= torch.mean(xprev, 0)

Now we if look at the first batch:

tensor(\[\[ 0.1808, \-0.0700\],  
        \[-0.3596, \-0.9152\],  
        \[ 0.6258,  0.0255\],  
        \[ 0.9545,  0.0643\],  
        \[ 0.3612,  1.1679\],  
        \[-1.3499, \-0.5102\],  
        \[ 0.2360, \-0.2398\],  
        \[-0.9211,  1.5433\]\])  
   
\[22\]  
0s

And we look at the averaged verison of this:

tensor(\[\[ 0.1808, \-0.0700\],  
        \[-0.0894, \-0.4926\],  
        \[ 0.1490, \-0.3199\],  
        \[ 0.3504, \-0.2238\],  
        \[ 0.3525,  0.0545\],  
        \[ 0.0688, \-0.0396\],  
        \[ 0.0927, \-0.0682\],  
        \[-0.0341,  0.1332\]\])

We see that the first element (first row here) is the same as the first input row, but the second element is the average of the first two rows, etc. This is called a “bag of words”.

Now we see that we have two for loops \- this is pretty inefficient \- how can we make this more efficient? With matrix multiplication\!

* What are we trying to do here? Looking at just one batch dimension, we have a T x C tensor. We want our output such that the first row of the output is the same as the first row of the input, the second row of the output is the column wise average of the first two rows, the third row of the output to be the average of the first three input rows, etc. Can we come up with a T X T matrix to do this?  
* Yes we can  
* The first row can be 1 0 0 … When this row is multiplied by the T x C matrix it will result in plucking out the first row  
* The second row can be 0.5 0.5 0 0 … When this row is multiplied by the T x C matrix it will resulting in the averaging of the first two rows  
* This is exactly what we need\! If we iterate on this we see that the T x T matrix will be a triangular matrix that looks like:

tensor(\[\[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.5000, 0.5000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.3333, 0.3333, 0.3333, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.2500, 0.2500, 0.2500, 0.2500, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.0000, 0.0000, 0.0000\],  
        \[0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.0000, 0.0000\],  
        \[0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.0000\],  
        \[0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250\]\])

* We can get this matrix by doing: 

a \= torch.tril(torch.ones(T, T))  
a \= a / torch.sum(a, 1, keepdim=True)  
a

So instead of doing 

xbow \= torch.zeros((B,T,C))  
for b in range(B):  
   for t in range(T):  
       xprev \= x\[b,:t+1\] \# (t,C)  
       xbow\[b,t\] \= torch.mean(xprev, 0)

We can do:

wei \= torch.tril(torch.ones(T, T))  
wei \= wei / wei.sum(1, keepdim=True)  
xbow2 \= wei @ x \# (B, T, T) @ (B, T, C) \----\> (B, T, C)  
Torch broadcasting rules will make the extra dimension of B for the wei tensor, and independently apply the T x T matrix on the T x C matrix, to get exactly the result we want\!

So now xbow2 is the same as xbow from earlier.

Now we can write the above commands in yet another manner:

tril \= torch.tril(torch.ones(T, T))  
wei \= torch.zeros((T,T))  
wei \= wei.masked\_fill(tril \== 0, float('-inf'))  
wei \= F.softmax(wei, dim=\-1)  
xbow3 \= wei @ x

Essentially the output for:

tril \= torch.tril(torch.ones(T, T))  
wei \= torch.zeros((T,T))  
wei \= wei.masked\_fill(tril \== 0, float('-inf'))

Will be 

tensor(\[\[0., \-inf, \-inf, \-inf, \-inf, \-inf, \-inf, \-inf\],  
        \[0., 0., \-inf, \-inf, \-inf, \-inf, \-inf, \-inf\],  
        \[0., 0., 0., \-inf, \-inf, \-inf, \-inf, \-inf\],  
        \[0., 0., 0., 0., \-inf, \-inf, \-inf, \-inf\],  
        \[0., 0., 0., 0., 0., \-inf, \-inf, \-inf\],  
        \[0., 0., 0., 0., 0., 0., \-inf, \-inf\],  
        \[0., 0., 0., 0., 0., 0., 0., \-inf\],  
        \[0., 0., 0., 0., 0., 0., 0., 0.\]\])  
---

\[ \]

And when we softmax along the row dimension, we exponentiate each element, and then normalize across the row dimension \- this will lead to the same matrix for wei we were getting earlier:

tensor(\[\[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.5000, 0.5000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.3333, 0.3333, 0.3333, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.2500, 0.2500, 0.2500, 0.2500, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.0000, 0.0000, 0.0000\],  
        \[0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.0000, 0.0000\],  
        \[0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.0000\],  
        \[0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250\]\])

Why do we want this third version if it is doing the same thing? Because of this crucial line:

wei \= torch.zeros((T,T))

For now we are setting these to be zero, saying that all previous tokens are equally as important for all tokens, but soon as we begin transformers these weights will not be constant. Some words will find certain other words more or less interesting. Some words will pay more or less “Attention” to these words. 

We will build on top of the bigram model:

* Instead of directly going from input token to output token, we will have a layer of indirection \- we will still have an embeddings table but that dimension of that will be independent of the number of output tokens \- then we will feed the output of the embedded input into a linear layer, whose output will be the vocab size dimension  
* We want to include the information for the position of each character, so we include position\_embedding\_table \- in the forward function we will pass in torch.arange(T, device=device) into the self.position\_embedding\_table() and we get a T X C tensor. We can add this position embedding to each batch of token embeddings right before passing the token embeddings into the lm\_head(). Now when passing context into the lm\_head we have both the information about what the individual tokens represent and also the positional information about where each token is  
* All this information isnt actually helping our simple bigram model very much, but as tokens start communicating with self attention this information will be used to get good results

OKAY NOW LETS IMPLEMENT SELF ATTENTION\!\!\!

* Back to the trick in self.attention \- we have the following piece of code:

torch.manual\_seed(1337)  
B,T,C \= 4,8,32 \# batch, time, channels  
x \= torch.randn(B,T,C)

tril \= torch.tril(torch.ones(T, T))  
wei \= torch.zeros((T,T))  
wei \= wei.masked\_fill(tril \== 0, float('-inf'))  
wei \= F.softmax(wei, dim=\-1)  
out \= wei @ x

Out.shape

* Wei starts with all 0s, making it so that each token pays equal amounts of attention (affinities are equal) to all previous tokens \- we want to change this so that how much attention a token pays to a previous token is data dependent  
* Here is how self-attention solves this: every token at each position will emit two vectors \- query and key vector. Query vector is “what am I looking for?”, and key is “what do I contain?” How do we get the affinities here? We dot product the queries with the keys \- this gives us the affinities.  
* Lets implement a single “head” of self attention \- 

\# let's see a single Head perform self-attention  
head\_size \= 16  
key \= nn.Linear(C, head\_size, bias=False)  
query \= nn.Linear(C, head\_size, bias=False)

* Head size is a hyperparameter and key and query are basically doing matrix multiplies (because there is no bias)  
* 

k \= key(x)   \# (B,T,C) \-\> (B, T, 16\)  
q \= query(x) \# (B,T,C) \-\>(B, T, 16\)

* Essentially for each batch for all the tokens, we have produced a key and a query vector (from the Key and Query matrices). There is no communication yet \- until now

wei \= q @ k.transpose(\-2, \-1) \# (B, T, 16\) @ (B, 16, T)

* So now instead of the all 0s for the wei (indicating equal affinity to all previous tokens), we can use this data dependent affinity matrix  
* Here is what the wei matrix looks like now (0th batch):

torch.manual\_seed(1337)  
B,T,C \= 4,8,32 \# batch, time, channels  
x \= torch.randn(B,T,C)

\# let's see a single Head perform self-attention  
head\_size \= 16  
key \= nn.Linear(C, head\_size, bias=False)  
query \= nn.Linear(C, head\_size, bias=False)

k \= key(x)   \# (B, T, 16\)  
q \= query(x) \# (B, T, 16\)

wei \= q @ k.transpose(\-2, \-1) \# (B, T, 16\) @ (B, 16, T)

tril \= torch.tril(torch.ones(T, T))  
\# wei \= torch.zeros((T,T))  
wei \= wei.masked\_fill(tril \== 0, float('-inf'))  
wei \= F.softmax(wei, dim=\-1)  
out \= wei @ x \# (B, T, T) x (B, T, C) \=\> (B, T, C)

Wei\[0\]:

Output is:

tensor(\[\[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.1574, 0.8426, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.2088, 0.1646, 0.6266, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.5792, 0.1187, 0.1889, 0.1131, 0.0000, 0.0000, 0.0000, 0.0000\],  
        \[0.0294, 0.1052, 0.0469, 0.0276, 0.7909, 0.0000, 0.0000, 0.0000\],  
        \[0.0176, 0.2689, 0.0215, 0.0089, 0.6812, 0.0019, 0.0000, 0.0000\],  
        \[0.1691, 0.4066, 0.0438, 0.0416, 0.1048, 0.2012, 0.0329, 0.0000\],  
        \[0.0210, 0.0843, 0.0555, 0.2297, 0.0573, 0.0709, 0.2423, 0.2391\]\],  
       grad\_fn=\<SelectBackward0\>)

* One more thing: we don't actually use the affinities in wei to aggregate the raw token embeddings, we aggregate the value vectors for each token \- we get value vectors in a similar fashion to how we got key and query vectors

torch.manual\_seed(1337)  
B,T,C \= 4,8,32 \# batch, time, channels  
x \= torch.randn(B,T,C)

\# let's see a single Head perform self-attention  
head\_size \= 16  
key \= nn.Linear(C, head\_size, bias=False)  
query \= nn.Linear(C, head\_size, bias=False)  
value \= nn.Linear(C, head\_size, bias=False)  
k \= key(x)   \# (B, T, 16\)  
q \= query(x) \# (B, T, 16\)

wei \= q @ k.transpose(\-2, \-1) \# (B, T, 16\) @ (B, 16, T)

tril \= torch.tril(torch.ones(T, T))  
\# wei \= torch.zeros((T,T))  
wei \= wei.masked\_fill(tril \== 0, float('-inf'))  
wei \= F.softmax(wei, dim=\-1)  
\# out \= wei @ x \# (B, T, T) x (B, T, C) \=\> (B, T, C)

v \= value(x) \# B T C \-\> B T head\_size  
out \= wei @ v \# B T T @ B T head\_size \=\> B T head\_size

out.shape

torch.Size(\[4, 8, 16\])  
   
\[14\]  
0s

* You can think of raw token embedding as private info about tokens \- so the queries are “what am I looking for?”, keys are “what information I contain”, and value is “if you find me interesting, here is what I will communicate to you”

Notes about self attention

* Attention is a communication mechanism in a directed graph \- this graph in our case has 8 nodes because there are 8 tokens in our sequence length, and the first node points to itself, the second node is pointed to by the first two nodes, all the way to the eighth node  
* Also there is no notion, these nodes dont have any idea where they are in space \- this is why we have positional encoding. This is different from convolution layers, which act in space  
* Batch items never talk to each other here \- in this analogy of graphs if the batch size is 4, there are 4 separated directed graphs  
* In autoregressive language modeling (text generation) it happens to be the case that future tokens only look at past tokens and not future tokens \- this is not necessarily the case, sometimes you can look at future tokens as well (e.g. sentiment analysis)  
* What we are implementing is a “decoder block” \- called decoder because it has this autoregressive format, we are “decoding an answer”  
* Self attention because keys queries and values are coming from x (self attending) \- but attention is much more general than that. For example encoder and decoder, queries come from x but keys and values come from a different block (can be from encoder block). Cross attention similarly pulls information from other sources rather than x itself  
* From attention is all you need paper, they divide the affinity matrix (our wei matrix) by square root of the head\_size \- the reason for this is that even if k and q are gaussian, dot product of them (wei) will scale on the order of the number of heads \- to control the variance we divide by square root of the head\_size

Now lets change our codebase with this self attention block

* We will add one Attention Head to this codebase:

class Head(nn.Module):  
    """ one head of self-attention """

    def \_\_init\_\_(self, head\_size):  
        super().\_\_init\_\_()  
        self.key \= nn.Linear(n\_embd, head\_size, bias=False)  
        self.query \= nn.Linear(n\_embd, head\_size, bias=False)  
        self.value \= nn.Linear(n\_embd, head\_size, bias=False)  
        self.register\_buffer('tril', torch.tril(torch.ones(block\_size, block\_size)))

    def forward(self, x):  
        B,T,C \= x.shape  
        k \= self.key(x)   \# (B,T,C)  
        q \= self.query(x) \# (B,T,C)  
        \# compute attention scores ("affinities")  
        wei \= q @ k.transpose(-2,-1) \* C \*\*-0.5 \# (B, T, C) @ (B, C, T) \-\> (B, T, T)  
        wei \= wei.masked\_fill(self.tril\[:T, :T\] \== 0, float('-inf')) \# (B, T, T)  
        wei \= F.softmax(wei, dim=-1) \# (B, T, T)  
        \# perform the weighted aggregation of the values  
        v \= self.value(x) \# (B,T,C)  
        out \= wei @ v \# (B, T, T) @ (B, T, C) \-\> (B, T, C)  
        return out

* This should look very familiar given our attention experiments in Google Colab  
* Now to embed this attention head into the existing language model, after the token embeddings and position embeddings are added together and before passing to the linear layer that gets us to our logits, we sent it through self.attention block \- note that we are passing in n\_embed as our head\_size, so if you input a (B T C) tensor we will also get a (B T C) tensor \- this way we can straight away pass the output of the attention block to the linear layer.  
* After training here is what the training loss, eval loss, and text generation looks like:

oagrawal@mew3:/nfs/oagrawal/andrej$ python3 v2.py  
step 0: train loss 4.2000, val loss 4.2047  
step 500: train loss 2.6911, val loss 2.7087  
step 1000: train loss 2.5196, val loss 2.5303  
step 1500: train loss 2.4775, val loss 2.4829  
step 2000: train loss 2.4408, val loss 2.4523  
step 2500: train loss 2.4272, val loss 2.4435  
step 3000: train loss 2.4130, val loss 2.4327  
step 3500: train loss 2.3956, val loss 2.4212  
step 4000: train loss 2.4041, val loss 2.3992  
step 4500: train loss 2.3980, **val loss 2.4084**

Whent iknt,  
Thowi, ht son, bth

Hiset bobe ale.  
S:  
O-' st dalilanss:  
Want he us he, vet?  
Wedilas ate awice my.

HDET:  
ANGo oug  
Yowhavetof is he ot mil ndill, aes iree sen cie lat Herid ovets, and Win ngarigoerabous lelind peal.  
\-hule onchiry ptugr aiss hew ye wllinde norod atelaves  
Momy yowod mothake ont-wou whth eiiby we ati dourive wee, ired thoouso er; th  
To kad nteruptef so;  
ARID Wam:  
ENGCI inleront ffaf Pre?

Wh om.

He-  
LIERCKENIGUICar adsal aces ard thinin cour ay aney Iry ts I fr af ve y  
oagrawal@mew3:/nfs/oagrawal/andrej$ 

* Let’s keep working \- our model is far from perfect right now. If you look into the Attention is all you need paper, there is something called mutli-head attention  
* What is multi-head attention \- instead of a single head of attention, you get multiple heads of attention in parallel, concat the result all together. See the diagram from the paper below  
* \[IMAGE ONE\]![][image1]  
* Lets apply this to our codebase. Here is the output with this change (below). One note, typically when we increase number of heads we also decrease the number of channels for each of these heads as well \- here we went from a single attention head with 32 channels to 4 attention heads running in parallel each with 8 dimensions.

oagrawal@mew3:/nfs/oagrawal/andrej$ python3 v2.py  
step 0: train loss 4.2227, val loss 4.2226  
step 500: train loss 2.6592, val loss 2.6733  
step 1000: train loss 2.4980, val loss 2.5064  
step 1500: train loss 2.4291, val loss 2.4349  
step 2000: train loss 2.3716, val loss 2.3844  
step 2500: train loss 2.3417, val loss 2.3561  
step 3000: train loss 2.3149, val loss 2.3347  
step 3500: train loss 2.2918, val loss 2.3171  
step 4000: train loss 2.2895, val loss 2.2868  
step 4500: train loss 2.2748, **val loss 2.2858**

Whent if bridcowd, whis byer that set bobe toe anthr-and mealleands:  
Warth foulque, vet?  
Wedtlay anes wice my.

HDY'n om oroug  
Yowns, tof is heir thil; dill, aes isee sen cin lat Hetilrov the and Win now onderabousel.

SFAUS:  
Shenser cechiry prugh aissthe, ye wing, u not  
To thig I whomeny wod mothake ont---An hat evibys wietit, stile weeshirecs poor gier; to  
To k danteref If sor; igre\! mef thre inledo the af Pre?

WISo myay I sup\!  
Atied is:  
Sadsal the E'd st hoin couk aar tey Iry to I frouf voul  
oagrawal@mew3:/nfs/oagrawal/andrej$ 

* When we look at the self attention block from the paper, we see that there are some similarities between what we’ve implemented so far and what the paper describes \- we have the token embeddings, the position embeddings, the multi head attention. But there are some differences as well \- we dont have the mutli head attention that combines information from the encoder to put in the decoder \- that is for encoder-decoder architectures \- we arent building that here, we are trying to build decoder only network for text generation. Also we see that before the final linear layer that maps our embedding dimension to the vocab size, inside of each attention block after the mutli head self attention block there is a feed forward block \- we will be implement this feed forward network

\[IMAGE TWO\]  
![][image2]

* Why do we need this feed forward network? What is the intuition behind this feed forward network? The intuition is the tokens have tokens amongst each other via the multi head self attention, but each token hasn't gotten enough time to think about the information its received  
* Once we implement this into our codebase our validation loss drops even more (not by much but still an improvement):

oagrawal@mew3:/nfs/oagrawal/andrej$ python3 v2.py  
step 0: train loss 4.1996, val loss 4.1995  
step 500: train loss 2.5993, val loss 2.6077  
step 1000: train loss 2.4629, val loss 2.4651  
step 1500: train loss 2.3974, val loss 2.3951  
step 2000: train loss 2.3297, val loss 2.3470  
step 2500: train loss 2.3018, val loss 2.3221  
step 3000: train loss 2.2831, val loss 2.2939  
step 3500: train loss 2.2496, val loss 2.2721  
step 4000: train loss 2.2436, val loss 2.2467  
step 4500: train loss 2.2288, **val loss 2.2414**

And the Ror  
Thow and is and thrad thom of oule.  
Sthr-' my dall ands:  
Warth fou qurord.  
War dilth ane aw crup and not, ut onour  
Yowns, tof it he cove lend lincath is ees, hain lat Het dulvets, and to poman is wables lill dite ullliser cecrivy prupthaiss hew youn's and knamopetell lownomthy wod moth keacal---A wher eiicks to thour rive cees, meds pood of he thu the hanterth po so;; igis\! my to thy ale ontat af Pried my of.  
WHINY ICHARD:  
Poid:  
Ardsal the Eget to uin cour ay andy Rry to chan the\!  
An

* Now we will intersperse the communication the computation \- instead of just having one attention block, lets repeat the attention block \- so now we will have the first blocks mutli head attention then the first blocks feed forward network, then the second blocks mutli head self attention block then the second blocks feed forward layer, etc.    
* Another change is residual connections \- you may have seen from transformer architecture that there are lines around the mutli head self attention and the feed forward network in each block \- these are residual connections\! 

For each block instead of having 

    def forward(self, x):  
        x \= self.sa(x)  
        x \= self.ffwd(x)  
        return x

You have 

    def forward(self, x):  
        x \= x \+ self.sa(x)  
        x \= x \+ self.ffwd(x)  
        return x

* What difference does this make? Because we are doing addition here, when you do backpropagation, for the addition operator the gradient flow through both “branches” \- by adding a residual connection for the mutli head self attention and the feed forward for each block, we are essentially building a highway for the gradient to reach the input really fast \- in fact in the beginning of training the gradient flow straight to the inputs, and only later do the gradients start affecting the multi head self attention blocks and the feedforward network  
* Why does addition lead to this super highway? Well think about it like this. If you have y \= x1 \+ x2, when we try to find the gradient for each of x1 and x2, we are essentially trying to find dx1/dy and dx2/dy. If you remember your calculus, the gradient of y would just be equal to both branches (in this case, because the coefficients are one, but you get the idea).  
* Another node \- because we are adding residual connections around the mutlihead self attention and feed forward layers, at the end of these modules we will add a projection \- for the self attention this project will be from n\_embd to n\_embd. For feed forward we will change things up a little bit:

Previous:

    def \_\_init\_\_(self, n\_embd):  
        super().\_\_init\_\_()  
        self.net \= nn.Sequential(  
            nn.Linear(n\_embd, n\_embd),  
            nn.ReLU(),  
        )

Now:

    def \_\_init\_\_(self, n\_embd):  
        super().\_\_init\_\_()  
        self.net \= nn.Sequential(  
            nn.Linear(n\_embd, 4 \* n\_embd),  
            nn.ReLU(),  
            nn.Linear(4 \* n\_embd, n\_embd),  
        )

* We are essentially adding some more compute to the end of each block.   
* Here is the performance of our transformer network after these changes (we have 3 transformer blocks):

oagrawal@mew3:/nfs/oagrawal/andrej$ python3 v2.py  
step 0: train loss 4.6255, val loss 4.6233  
step 500: train loss 2.3885, val loss 2.3850  
step 1000: train loss 2.2707, val loss 2.2686  
step 1500: train loss 2.1883, val loss 2.2109  
step 2000: train loss 2.1462, val loss 2.1833  
step 2500: train loss 2.1077, val loss 2.1546  
step 3000: train loss 2.0722, val loss 2.1446  
step 3500: train loss 2.0621, val loss 2.1204  
step 4000: train loss 2.0289, val loss 2.1128  
step 4500: train loss 2.0052, val loss 2.1047  
step 4999: train loss 1.9994, **val loss 2.0818**

And they bridce?

SOROROLEORWK:  
Hisel bube a enamegrad my dagalanss:  
Wact me us have but ceetlessay, away, my feanstar mere me  
Yount, to fid heart milled,  
What grive, send, will is therevers, and the now on you me, lord dime littishe courmby pruperais'll woy. Hurmake norfore blaves home.  
Who my thake of in on her eis as the most and To guixends pooce  
And sir  
he kind thrupter son; if hink:  
Edway male of wefife  
When my of.  
What suk\!  
Kered is a adaple,  
And he mavein couke arate  
Hire to chan the for

* So now we’ve implement the “add” part of the transformer diagram  
* Now we will implement another thing that will help with training \- layer norm  
* Remember we implemented batch normalization before? Where we normalize across the batch dimension \- to make each node have zero mean and unit std dev  
* What is the difference between BatchNorm and LayerNorm \- instead of normalizing across batch dimension \- we normalize across rows \- in other words it normalizes each example rather than across examples in a batch  
* Another note \- from the transformer diagram \- they normalized after the transformation \- since then people have figured out to normalize before the transformation  
* When we do layer norm, we will normalize across the channel dimension (the batch and time dimensions act like batch dimensions)

oagrawal@mew3:/nfs/oagrawal/andrej$ python3 v2.py  
step 0: train loss 4.3103, val loss 4.3097  
step 500: train loss 2.4000, val loss 2.4009  
step 1000: train loss 2.2645, val loss 2.2663  
step 1500: train loss 2.1667, val loss 2.1891  
step 2000: train loss 2.1323, val loss 2.1685  
step 2500: train loss 2.0802, val loss 2.1290  
step 3000: train loss 2.0527, val loss 2.1240  
step 3500: train loss 2.0428, val loss 2.1043  
step 4000: train loss 2.0121, val loss 2.0911  
step 4500: train loss 1.9904, val loss 2.0918  
step 4999: train loss 1.9812, **val loss 2.0597**

And they bridle.

SOROR To beer a seek obe don.  
Sagrad my dagalanss:  
Watther us hear buble dilt  
Hate away, my fears'd of of my  
Yourseld foitie bettlit now  
Whimes if ensen cim;  
Stistaid ove the the me now on that thell in a wall thus, on himy pruppiness hiw you:  
That I mandpetelives  
Momery would that  
To Winson her eis all'd they srive will ime sto-deal the the the danter, the son; in him shall eyed Morctated dare?

KISTINUS:  
If be\!

GRESNY:

Sadave the Edwall?

GRAKE Masceave  
Hir-bromence you\! My  
oagrawal@mew3:/nfs/oagrawal/andrej$ 

* The val loss seems to be improving  
* At this point we have a pretty solid transformer network \- lets try to scale this up  
* Added dropout layers \- we add this at the very end of mutli head self attention and feed forward (right before we are merging the residual path with the residual connection) and we can also drop out before we use wei to compute our affinities right before we dot product with the values \- this is like randomly preventing some tokens from talking to each other \- this can be quite in depth, but we add it here as a regularization technique so that we can prevent overfitting as we scale up  
* Here are the hyperparameters \-   
* batch\_size \= 64 \# how many independent sequences will we process in parallel?  
* block\_size \= 256 \# what is the maximum context length for predictions? (this is way more than 8\)  
* max\_iters \= 5000  
* eval\_interval \= 500  
* learning\_rate \= 3e-4  
* device \= 'cuda' if torch.cuda.is\_available() else 'cpu'  
* eval\_iters \= 200  
* n\_embd \= 384  
* n\_head \= 6 (so each block in our mutli head attention will have 64 chanels)  
* n\_layer \= 6 (we have 6 blocks stacked on top of each other)  
* dropout \= 0.2 (20 percent of neurons will be deactivated each forward and backward pass randomly)  
* Lets see what our validation loss is…

oagrawal@mew3:/nfs/oagrawal/andrej$ python3 v2.py  
step 0: train loss 4.2849, val loss 4.2823  
step 500: train loss 2.0040, val loss 2.0911  
step 1000: train loss 1.5949, val loss 1.7782  
step 1500: train loss 1.4385, val loss 1.6410  
step 2000: train loss 1.3406, val loss 1.5710  
step 2500: train loss 1.2795, val loss 1.5348  
step 3000: train loss 1.2272, val loss 1.5110  
step 3500: train loss 1.1826, val loss 1.4935  
step 4000: train loss 1.1465, val loss 1.4901  
step 4500: train loss 1.1092, val loss 1.4771  
step 4999: train loss 1.0763, **val loss 1.4903**

Had you to proved to my sistal lawful boy:  
Right abhors and one me: shall I have so,  
That hear my father like die the gave money--  
Heart himself mine honour'. Saize, die\! trump your  
He will'd fourteen your complots, Waminollies  
Were  without and tie howmage of your hands,--  
And I am you poor empt of the redender,  
I am delivered and send it doth school;  
But a person being of man alterous joy  
Can their mover: they were a monister offence,  
Some discenteditation of fools rights: as they we stand die

* Not too bad\!  
* Why does the attention is all you need look a little different than what we built? They were dealing with machine translation (e.g. french to english. They would take French and pass it to an encoder block, then the decoder blocks start decoding english, conditioned on the french. This mixture happens in the second multi head attention (instead of self attention though it is cross attention here). 

Whoo that was a lot. So based on what we learned today, How can we train ChatGPT ourselves?

* There are two stages to training ChatGPT \- PreTraining and Finetuning  
* Pretraining \- we are feed a bunch of text to a decoder only block \- we basically train something that babbles  
* So we trained a 10M parameter model on 300K tokens on an A100 GPU  
* The difference \- the scale \- GPT 3 is 175B parameter trained on 300B tokens \- the scale is much different. Actually the model is almost identical to what we just created \- but the scale of the model and the data and the training is vastly different \- there are huge infra challenges that we didnt really have  
* After Pre Training we get a document completer \- not a chatbot. To get a chatbot (and align it), its a three stage process \- 1\) get QA examples and fine tune it 2\) different graders look at the responses and ranks them to reward or punish the model, this ranking data is used to train a reward model and 3\) Run PPO (Policy Gradient Reinforcement Learning Optimizer) using this reward model  
* There is a whole fine tuning stage  
* 

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAYsAAADYCAYAAAAajc9mAABj1UlEQVR4Xuy9B1RVV9o+PmvWlDVlfTOZ9B6Nml4mpkeTMcWYOhPTjDWWWLEiRanSpJcQem8fvUovMnTHAn40gR82MILIH9vYMpM8//3syyV4BQGjAmE/a73rnrPPPvu859xz3me/726/gIKCgoKCwgD4hW6CgoKCgoKCLhRZKCgoKCgMCEUWCgoKCgoDQpGFgoKCgsKAUGShoKCgoDAgFFkoKCgoKAwIRRYKCgoKCgNCkYWCgoKCwoBQZKGgoKCgMCAUWSgoKCgoDAhFFgoKCgoKA0KRhYKCgoLCgFBkoaCgoKAwIBRZKCgoKCgMCEUWCgoKCgoDQpGFgoKCgsKAUGShoKCgoDAgFFkoKCgoKAwIRRYKCgoKCgNCkYWCgoKCwoBQZKGgoKCgMCAUWSgoKCgoDAhFFgoKCgoKA0KRhYKCgoLCgFBkoaCgoKAwIG44Wezbtw9nz57FkSNHdA9dEQcPHkRXV5du8mVobW3F8ePHe/YvXryIkydPSjl16hR++OGHXrmHhu+///6Ssq4W//3vf1BbW6ub/JPQ0dGhm3RNUVdXp5ukMErBd5fv8HfffXdJOr8N7fvd33dy4sQJHDhwQDe53/dD93vRXpvC72mo2Lt3r27SJbie3wFtC/Ueq7hhZEED+dJLL2HTpk14/fXX8cQTT+hm6RcFBQX4y1/+gqKiIt1Dl4Av0u23346srKyetKamJrzwwgu4++678dVXX0kdli1bJtOvBH5I58+fvyTtzJkz+Oyzz/DrX/8aX375JaZOnYKPZ86U5DcULFmyROo0FPSlT2+89tprKCsruySt9zkDnd8XTp8+3bM9ZcoUHDt2rNdRhdEKX19f/OIXv4Cent4l6YGBgTJ90aJFfb4rzc3NeOqpp2BmZib3B3o/WAbLYpmOjo4yTXvtL774YsgVrqioKHluf6B9eOONN3STL9Gz9/ZgoT1n6dKll9iWsYb+n/w1RkZGBu6///6eGsucOXN0clwZfEkHIguCRlj3D928ebM0plqEhobi97///RVrKStXrsSePXt0k5GWloabb75ZbrOW8ac//QkBAQE6ua4M6jdUsuhPH4K1Our00UcfXZLe+5wrnd8XLly4gOnTp+smK/xMcNddd+Gmm266pKb87rvvSmNcUVHRK+elWLVqlSSLwb4f5eXlsszensr//M//ICcnp1euweNKZDF37lz5Xff2cvbv3y/Tibi4uB7SGiyu5pyfK/p/8tcYR48exR//+Ef5grW1tUl3lmBtZcOGDbK2b25uLtP459ja2krj19LSItOefvppSRZkeUtLS3zyySfYuHGjPNbY2CjzkhTuuOOOy8jC1NT0ErIgnn/+eekdEN7e3jIPa0eZmZnYvXu3/JCo06FDhy45Lz09vYcseA+8JwsLC+llzJ49Gw8//LBMt7Kywrp16/C3v/2tx21nPtZOqCvJoqamBk8++aT8dXNzwzPPPCPz6T6TK+lDkAiys7Pxu9/9rud59T6HBNf7fHd3d3kOnyFDdnyer7zyiiRw6tPQ0AA/Pz95b7wPenbUl2TD5697bykpKXjwwQdhYGCAxx9/HLGxsToaKow00IDed9992LJli9wvLCyU2zTGO3bsQEREBP7617/2eAf0hgl6IySL/t4PXbAsXQPPClZubq7c1n0XSSKGhobSg8/Ly5N5+H59+umn8v3SLUsL2he+3/y2tN81MWvWLPlN+vj44NFHH5X2h/daXV0t33vuh4eHy/A4vwGe+9xzz0kdSKTac+jVsGx+pwT15HN4++23YWNjI78LXuvDDz+U+adNm3ZVYbaRjL6f/HUCaxk0Krfccot8AYiPP/5YGkc+bBpIbRprLnz4dFsJLVnY29vLl8vDw0O+OAy9fP755/KFJfjnDoYs+LHQ2PEloaEndu7cKWs9/EAeeuihPl9+kgWNMl+qt956SxpN1pro+Xh5ecmXlrox3EaQ9EhCrOFMnTpVpkVHR/d4Fo888oi8Ll14LQn19Uz604d5tF7aq6++KvXRovc52m3Km2++CX9/f9x7773SQPDDnThxomzfWbhwIaytraU+/J+04HHq2de98f4ZmiMR8cPjc1EY2ViwYAG2bt0qw7P83xkWYpuglixouFnBIPifzpgxQ25ryaK/90MXWrLg9bTCd4XvXF/vIo00PX6SEb9rgt8IddTq1xf4TvI8EgG/4c7OTplO3d955x25zXeb9oN477334OnpieXLl+PPf/6zfIdffvllqQvvjWm658yfP1++88zL+6WNol633nor8vPzYWRkJJ8jwe/tSh7aaETfT/46gEaUoCFmDfwPf/iD/FNYy+BD7w3W7unu0rhqXUAtWZD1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>

[image2]: <data:image/png;base64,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>