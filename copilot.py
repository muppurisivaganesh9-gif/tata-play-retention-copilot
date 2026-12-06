"""Part D: ticket prompts, validated extraction, policy RAG and retention briefs."""
from pathlib import Path
from typing import Literal,Optional
import json,re,csv
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from pydantic import BaseModel,Field,ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from llm_client import call_llm
import mock_llm
from joblib import load
from features import add_recharge_features,FEATURES
ROOT=Path(__file__).resolve().parent
POLICY_DIR=ROOT/'data/policies'; OUT=ROOT/'outputs'
FALLBACK="I don't have enough information to answer that."

class TicketRecord(BaseModel):
    """Validated fields extracted from a support ticket."""
    subscriber_id:Optional[str]=None
    category:Literal['billing','signal','plan_change','cancellation','other']
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool

class RetentionBrief(BaseModel):
    """Validated retention action and its supporting policy source."""
    subscriber_id:str
    risk_band:Literal['High','Medium','Low']
    recommended_action:str
    policy_source:str

def invoke_prompt(prompt_value):
    """Convert a LangChain prompt value into API messages and call the client."""
    messages=[{'role':m.type if m.type!='human' else 'user','content':m.content} for m in prompt_value.to_messages()]
    return call_llm(messages)

def make_collection(size=400,overlap=60,name='policy_chunks'):
    """Chunk policy files and index them in an in-memory cosine Chroma collection."""
    client=chromadb.Client()
    try: client.delete_collection(name)
    except Exception: pass
    ef=embedding_functions.ONNXMiniLM_L6_V2()
    col=client.create_collection(name=name,metadata={'hnsw:space':'cosine'},embedding_function=ef)
    docs=[]; metas=[]; ids=[]
    for path in sorted(POLICY_DIR.glob('*.txt')):
        txt=path.read_text()
        for j,start in enumerate(range(0,len(txt),size-overlap)):
            if start+overlap>=len(txt): break
            docs.append(txt[start:start+size]); metas.append({'source':path.name,'chunk':j}); ids.append(f'{path.stem}_{j:02d}')
    col.add(ids=ids,documents=docs,metadatas=metas)
    return client,col

def retrieve(collection,query,k=3):
    """Return the nearest policy chunks with cosine similarity and source metadata."""
    res=collection.query(query_texts=[query],n_results=k)
    return [{'source':m['source'],'similarity':1-float(d),'text':t,'chunk':m['chunk']} for d,m,t in zip(res['distances'][0],res['metadatas'][0],res['documents'][0])]

def answer_policy(question,collection,threshold):
    """Answer only when retrieval clears the threshold, grounding the model in top chunks."""
    hits=retrieve(collection,question,3)
    if not hits or hits[0]['similarity']<threshold: return FALLBACK,[x['source'] for x in hits],hits
    context='\n\n'.join(f"[{x['source']}]\n{x['text']}" for x in hits)
    system='POLICY ASSISTANT. Answer the question using only the context below. If the answer is not in the context, say you do not have enough information.'
    user=f'CONTEXT:\n{context}\nQUESTION:\n{question}'
    ans=call_llm([{'role':'system','content':system},{'role':'user','content':user}])
    return ans,[x['source'] for x in hits],hits

def classifier_run(tickets,examples,prompt_kind):
    """Run one classifier prompt style over readable tickets and return predictions."""
    base=('TICKET CLASSIFIER. You are a support-ticket classifier. Classify each ticket into exactly one of these labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.')
    if prompt_kind=='weak': system='TICKET CLASSIFIER. Classify the ticket.'
    elif prompt_kind=='zero_shot': system=base
    else:
        examples_text='\n'.join(f'Ticket: {row.text}\nLabel: {row.label}' for row in examples.itertuples())
        system=base+'\nExamples:\n'+examples_text
    prompt=ChatPromptTemplate.from_messages([('system',system),('human','{ticket}')])
    chain=prompt | invoke_prompt | StrOutputParser()
    mock_llm.reset(); rows=[]; recovered=0
    for row in tickets.itertuples():
        before=mock_llm._state['calls']; result=chain.invoke({'ticket':row.text}); after=mock_llm._state['calls']
        recovered += (after-before)-1
        rows.append((row.ticket_id,row.true_category,result))
    valid=sum(x[2] in mock_llm.LABELS for x in rows); correct=sum(x[2]==x[1] for x in rows)
    return rows,valid,correct,recovered

def extract_tickets(tickets):
    """Extract all ticket records with Pydantic validation, two retries and manual review."""
    parser=PydanticOutputParser(pydantic_object=TicketRecord)
    prompt=ChatPromptTemplate.from_messages([('system','TICKET EXTRACTOR. Extract the ticket fields and return the required JSON.\n{format_instructions}'),('human','{ticket}')]).partial(format_instructions=parser.get_format_instructions())
    last_reply={'text': ''}
    def capture(prompt_value):
        last_reply['text']=invoke_prompt(prompt_value)
        return last_reply['text']
    chain=prompt | capture | parser
    mock_llm.reset(); output=[]; first_fail=[]
    for row in tickets.itertuples():
        messages=[{'role':'system','content':'TICKET EXTRACTOR. Extract the ticket fields and return the required JSON.\n'+parser.get_format_instructions()},{'role':'user','content':row.text}]
        attempts=0; record=None; status='manual_review'
        for attempt in range(3):
            attempts+=1
            try:
                if attempt==0: record=chain.invoke({'ticket':row.text})
                else:
                    last_reply['text']=call_llm(messages)
                    record=parser.parse(last_reply['text'])
                status='valid'; break
            except Exception as exc:
                if attempt==0: first_fail.append(str(exc))
                if attempt<2:
                    bad=last_reply['text']
                    # preserve the original ticket as the first user message; add bad assistant output and validation feedback
                    if attempt==0: messages.append({'role':'assistant','content':bad})
                    messages.append({'role':'user','content':'VALIDATION ERROR: '+str(exc)})
        output.append({'ticket_id':row.ticket_id,'status':status,'attempts':attempts,'record':record.model_dump() if record else None})
    (OUT/'ticket_extractions.jsonl').write_text('\n'.join(json.dumps(x) for x in output)+'\n')
    return output,first_fail

def build_brief(subscriber_id,priority,segments,collection,model):
    """Build, validate and consistency-check a retention brief for one subscriber."""
    import sqlite3,numpy as np
    with sqlite3.connect(ROOT/'data/tataplay.db') as con:
        sub=pd.read_sql_query('SELECT * FROM subscribers WHERE subscriber_id=?',con,params=(subscriber_id,))
        feats=pd.read_sql_query("""SELECT subscriber_id,
          SUM(CASE WHEN lower(status)='success' THEN 1 ELSE 0 END) n_success_6m,
          SUM(CASE WHEN lower(status)='failed' THEN 1 ELSE 0 END) n_failed_6m,
          MAX(CASE WHEN lower(status)='success' THEN recharge_date END) last_success
          FROM recharges WHERE subscriber_id=? AND recharge_date<='2026-03-31' GROUP BY subscriber_id""",con,params=(subscriber_id,))
    if sub.empty: raise ValueError(f'Unknown subscriber {subscriber_id}')
    sub=sub.replace({None:np.nan}); row=sub.iloc[0]
    nf=int(feats.n_failed_6m.iloc[0]) if not feats.empty and pd.notna(feats.n_failed_6m.iloc[0]) else 0
    ns=int(feats.n_success_6m.iloc[0]) if not feats.empty and pd.notna(feats.n_success_6m.iloc[0]) else 0
    recency=(pd.Timestamp('2026-03-31')-pd.to_datetime(feats.last_success.iloc[0])).days if not feats.empty and pd.notna(feats.last_success.iloc[0]) else np.nan
    for k,v in {'n_success_6m':ns,'n_failed_6m':nf,'recency_days':recency}.items(): sub[k]=v
    score_row=sub[FEATURES].replace({None:np.nan})
    rescored=float(model.predict_proba(score_row)[0,1])
    stored=float(priority.loc[priority.subscriber_id==subscriber_id,'churn_probability'].iloc[0])
    assert round(rescored,4)==round(stored,4),(subscriber_id,rescored,stored)
    band='High' if stored>=.40 else ('Medium' if stored>=.20 else 'Low')
    segment=segments.loc[segments.subscriber_id==subscriber_id,'segment_name'].iloc[0]
    query=f'retention offer for a {band} risk subscriber with {int(row.tenure_months)} months tenure and {nf} failed recharges'
    hits=retrieve(collection,query,3); ctx='\n\n'.join(f"[{h['source']}]\n{h['text']}" for h in hits)
    system='RETENTION BRIEF. Reply with one JSON object only and use only the policy context. Do not invent policy.'
    user=(f'FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(row.tenure_months)}\nfailed_recharges_6m: {nf}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{ctx}')
    parser=PydanticOutputParser(pydantic_object=RetentionBrief); messages=[{'role':'system','content':system+'\n'+parser.get_format_instructions()},{'role':'user','content':user}]
    brief=None
    for attempt in range(3):
        raw=call_llm(messages)
        try:
            brief=parser.parse(raw)
            if brief.subscriber_id!=subscriber_id or brief.risk_band!=band or brief.policy_source not in {p.name for p in POLICY_DIR.glob('*.txt')}: raise ValueError('Retention brief consistency check failed')
            break
        except Exception as exc:
            if attempt==2: raise
            messages.extend([{'role':'assistant','content':raw},{'role':'user','content':'VALIDATION ERROR: '+str(exc)}])
    return {'subscriber_id':subscriber_id,'churn_probability':stored,'tenure_months':int(row.tenure_months),'failed_recharges_6m':nf,'segment':segment,'risk_band':band,'brief':brief.model_dump()}

def client_demonstrations():
    """Run the required HTTP error, truncation, memory and rate-limit demonstrations."""
    mock_llm.reset()
    no_auth=mock_llm.post(mock_llm.URL,headers={},json={'model':'demo','messages':[{'role':'user','content':'hello'}]})
    wrong=mock_llm.post('https://wrong.example/chat',headers={'Authorization':'Bearer x'},json={'model':'demo','messages':[{'role':'user','content':'hello'}]})
    print('CLIENT_ERRORS',no_auth.status_code,wrong.status_code)
    mock_llm.reset(); short=mock_llm.post(mock_llm.URL,headers={'Authorization':'Bearer x'},json={'model':'demo','messages':[{'role':'system','content':'hello'},{'role':'user','content':'hello'}],'max_tokens':3})
    print('CLIENT_LENGTH',short.json()['choices'][0]['finish_reason'])
    mock_llm.reset(); one=call_llm([{'role':'user','content':'What is my name?'}]); two=call_llm([{'role':'user','content':'My name is Asha.'},{'role':'assistant','content':'Nice to meet you.'},{'role':'user','content':'What is my name?'}])
    print('CLIENT_MEMORY',one,two)
    mock_llm.reset(); [call_llm([{'role':'user','content':f'hello {i}'}]) for i in range(30)]
    print('CLIENT_RATE_LIMIT',mock_llm._state['calls'],mock_llm._state['calls']-30)

def run():
    """Execute classification, extraction, RAG evaluation and all 15 retention briefs."""
    OUT.mkdir(exist_ok=True)
    client_demonstrations()
    tickets=pd.read_csv(ROOT/'data/raw/tickets.csv'); readable=tickets[tickets.text!='...'].reset_index(drop=True)
    examples=pd.read_csv(ROOT/'data/raw/few_shot_examples.csv')
    for kind in ['weak','zero_shot','few_shot']:
        rows,valid,correct,recovered=classifier_run(readable,examples,kind); print('CLASSIFIER',kind,valid,correct,round(correct/len(rows)*100,2),recovered)
        if kind=='zero_shot': zero={r[0]:r[2] for r in rows}
        if kind=='few_shot': few={r[0]:r[2] for r in rows}
    wrong_ids=[tid for tid in few if few[tid] != next(x.true_category for x in readable.itertuples() if x.ticket_id==tid)]
    print('FEW_SHOT_ERRORS',[(tid,readable.loc[readable.ticket_id==tid,'text'].iloc[0]) for tid in wrong_ids])
    pd.DataFrame([{'ticket_id':x.ticket_id,'true_category':x.true_category,'zero_shot':zero[x.ticket_id],'few_shot':few[x.ticket_id]} for x in readable.itertuples()]).to_csv(OUT/'ticket_classification.csv',index=False)
    extracted,failures=extract_tickets(tickets); print('EXTRACTION',pd.Series([x['status'] for x in extracted]).value_counts().to_dict(),'first_failures',len(failures))
    client,col=make_collection(); print('POLICY_CHUNKS',col.count())
    evaldf=pd.read_csv(ROOT/'data/raw/policy_eval.csv'); retrieval=[]
    for row in evaldf.itertuples():
        ans,sources,hits=answer_policy(row.question,col,.32)
        ungrounded=call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer the question.'},{'role':'user','content':row.question}])
        retrieval.append({'question':row.question,'expected_file':row.expected_file,'top1_source':hits[0]['source'] if hits else '', 'top1_similarity':hits[0]['similarity'] if hits else 0,'hit_at_3':row.expected_file in [h['source'] for h in hits] if row.expected_file else False,'grounded_answer':ans,'ungrounded_answer':ungrounded})
    pd.DataFrame(retrieval).to_csv(OUT/'rag_eval.csv',index=False)
    ans=[x for x in retrieval if x['expected_file']]; unans=[x for x in retrieval if not x['expected_file']]
    print('RAG',sum(x['hit_at_3'] for x in ans),len(ans),'top1',sum(x['top1_source']==x['expected_file'] for x in ans),'similarity',min(x['top1_similarity'] for x in ans),max(x['top1_similarity'] for x in ans),'unanswerable',[x['top1_similarity'] for x in unans])
    def words(text): return set(re.findall(r'[a-z]+',text.lower()))-mock_llm.STOP
    keyword_hits=0
    for row in evaldf[evaldf.expected_file!=''].itertuples():
        qw=words(row.question); ranked=[]
        for path in sorted(POLICY_DIR.glob('*.txt')): ranked.append((len(qw & words(path.read_text())),path.name))
        ranked.sort(key=lambda z:(-z[0],z[1])); keyword_hits += ranked[0][1]==row.expected_file
    print('KEYWORD_BASELINE',keyword_hits,'of',len(ans))
    # smaller chunks evaluation
    _,small=make_collection(200,30,'policy_chunks_small'); print('SMALL_CHUNKS',small.count())
    fact_in_top3=0; fact_in_answers=0
    for row in evaldf[evaldf.expected_file!=''].itertuples():
        sh=retrieve(small,row.question,3); has_fact=row.expected_fact.lower() in ' '.join(x['text'] for x in sh).lower(); fact_in_top3 += has_fact
        sa,_,_=answer_policy(row.question,small,.32); fact_in_answers += row.expected_fact.lower() in sa.lower()
    print('SMALL_CHUNK_FACTS',fact_in_top3,'of',len(ans),'grounded',fact_in_answers,'of',len(ans))
    # Retention briefs
    priority=pd.read_csv(OUT/'retention_priority.csv'); segments=pd.read_csv(OUT/'segments.csv'); model=load(OUT/'churn_model.joblib')
    briefs=[build_brief(sid,priority,segments,col,model) for sid in priority.subscriber_id]
    (OUT/'retention_briefs.jsonl').write_text('\n'.join(json.dumps(x) for x in briefs)+'\n')
    print('BRIEFS',len(briefs),pd.Series([x['risk_band'] for x in briefs]).value_counts().to_dict(),pd.Series([x['brief']['recommended_action'] for x in briefs]).value_counts().to_dict())
if __name__=='__main__': run()
