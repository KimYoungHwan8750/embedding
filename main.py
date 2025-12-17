from FlagEmbedding import BGEM3FlagModel

# 1. 모델 로드 (CPU라면 use_fp16=False, GPU라면 True 권장)
# BAAI/bge-m3 모델을 허깅페이스에서 자동으로 다운로드하여 로드합니다.
model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True) 

# 2. 임베딩할 문자열 정의
sentences = ["Hello World", "안녕하세요 세상아"]

# 3. 임베딩 수행 (encode 메서드 사용)
# return_dense=True는 일반적인 1024차원 벡터를 반환받겠다는 의미입니다.
output = model.encode(sentences, batch_size=12, max_length=8192)
# 현재 output 변수에 딕셔너리가 담겨있으므로:
embeddings = output['dense_vecs']

# 이제 반복문을 돌며 값을 출력합니다.
for sentence, embedding in zip(sentences, embeddings):
    print(f"문장: {sentence}")
    print(f"임베딩 차원: {len(embedding)}") # 1024가 나올 겁니다.
    
    # 실제 벡터(숫자 리스트) 출력
    print(f"벡터 데이터: {embedding}") 
    print("-" * 30)