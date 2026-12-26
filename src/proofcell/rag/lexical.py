"""Small BM25 baseline for classroom-sized corpora. No embeddings or LLM are used."""
import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r'[\w]+(?:[-.][\w]+)*',text.casefold())


def search(question,documents,k=5):
    """Return the top matching records plus a BM25 score. Larger scores rank first."""
    docs=list(documents)
    counts=[Counter(tokens(doc['text'])) for doc in docs]
    n=len(docs)
    if not n:
        return []
    avg=sum(c.total() for c in counts)/n or 1
    frequency=Counter(word for c in counts for word in c)
    query=set(tokens(question))
    results=[]
    for doc,c in zip(docs,counts,strict=True):
        score=0.0
        for word in sorted(query.intersection(c)):
            df=frequency[word]
            idf=math.log(1+(n-df+0.5)/(df+0.5))
            score+=idf*c[word]*2.5/(c[word]+1.5*(0.25+0.75*c.total()/avg))
        if score>0:
            results.append(dict(doc,score=round(score,6)))
    return sorted(results,key=lambda d:d['score'],reverse=True)[:k]
