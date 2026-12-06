"""Reliable wrapper around the supplied offline mock or an optional live endpoint."""
import os,time
import mock_llm

BASE_DELAY=0.05

def call_llm(messages,temperature=0.0,max_tokens=300,headers=None,url=None):
    """Call the configured chat endpoint, retrying only HTTP 429 up to three times."""
    mode=os.getenv('LLM_MODE','mock').lower()
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    if mode=='live':
        import requests
        endpoint=os.getenv('LLM_URL','https://openrouter.ai/api/v1/chat/completions')
        key=os.getenv('LLM_API_KEY','')
        if not key: raise RuntimeError('LLM_API_KEY must be set when LLM_MODE=live')
        request_headers={'Authorization':f'Bearer {key}','Content-Type':'application/json'}
        post=lambda: requests.post(endpoint,headers=request_headers,json=payload,timeout=60)
    else:
        endpoint=url or mock_llm.URL
        request_headers=headers if headers is not None else {'Authorization':'Bearer offline-demo-token','Content-Type':'application/json'}
        post=lambda: mock_llm.post(endpoint,headers=request_headers,json=payload)
    for retry in range(4):
        response=post()
        if response.status_code==200:
            body=response.json()['choices'][0]
            if body.get('finish_reason')=='length':
                print('WARNING: model response was truncated (finish_reason=length)')
            return body['message']['content']
        if response.status_code==429 and retry<3:
            time.sleep(BASE_DELAY*(2**retry)); continue
        raise RuntimeError(f'LLM request failed: HTTP {response.status_code}: {response.text}')
    raise RuntimeError('LLM request failed after three retries')
