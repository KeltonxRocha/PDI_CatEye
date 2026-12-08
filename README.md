# Reconhecimento individual de gatos

Detecta gatos em imagens e vídeos e identifica cada um por comparação com referências cadastradas. A arquitetura segue as cinco etapas de [Lemos et al. (2025)](https://seer.ufrgs.br/index.php/rita/article/download/143684/94880), DOI 10.22456/2175-2745.143684.

1. Amostra o vídeo a 20 FPS por padrão, respeitando o FPS nativo, ou lê uma imagem.
2. Redimensiona o frame para 640 × 640 e usa YOLOv8n COCO exclusivamente para a classe 15. As caixas voltam à escala original antes de extrair os recortes.
3. Converte cada recorte para RGB, redimensiona para 299 × 299 e aplica o pré-processamento da InceptionV3. A saída do pooling global tem 2048 valores.
4. Consulta o KNN sobre o Storage local. O padrão é K=1 e distância cosseno.
5. No vídeo, vota com os rótulos brutos do frame atual e dos últimos 60 frames processados. O limite de IoU é estritamente maior que 0,7. Em cada frame anterior, a associação é um para um em ordem de maior IoU. Em empate de votos, prevalece o voto mais recente. Frames vazios também consomem uma posição da janela.

O YOLOv8n COCO localiza o gato inteiro. A votação usa posição e sobreposição, por isso pode perder continuidade após movimentos bruscos ou oclusões. Seu custo por frame é constante para uma janela e um limite de detecções fixos. Com parâmetros variáveis, examina até X × D² pares e guarda até X × D detecções, em que X é a janela e D é o limite de detecções por frame. Ordenar os pares candidatos acrescenta até um fator logarítmico ao tempo.

## Instalação

Use Python 3.10–3.12. Na pasta do projeto, execute:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py --help
```

No Linux, para instalar as versões CPU de PyTorch e TorchVision, execute antes do último comando de instalação:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

Na primeira execução, Ultralytics pode baixar `yolov8n.pt` e Keras pode baixar os pesos ImageNet. Quando `models/embedder.keras` está disponível, ele é usado por padrão. Na ausência desse arquivo, o programa registra um aviso e usa ImageNet. Use `--embedder` para indicar um extrator específico e `--device cpu` para selecionar CPU no YOLO.

## Cadastro e reconhecimento

```bash
python main.py add-cat --name Luna --images fotos/luna
python main.py add-other --images fotos/desconhecidos
python main.py list-cats
python main.py predict-image --input entrada.jpg --output saidas/anotada.jpg
python main.py predict-video --input entrada.mp4 --output saidas/anotado.mp4 \
  --fps 20 --voting-window 60 --k 1 --metric cosine
python main.py remove-cat --name Luna
```

- `--images` aceita arquivos e diretórios na mesma chamada. Use uma foto com um único gato ou passe `--cropped` se as imagens já forem recortes. O cadastro de um gato conhecido gera três variações por foto, além do original. Ajuste com `--augmentations`.
- Use uma foto de um gato distinto por referência de `outra`. A CLI informa a proporção de embeddings dessa classe e alerta fora da faixa de 15% a 25%. Fotos adicionais e variações de cada gato conhecido mudam essa proporção.
- O Storage padrão é `data/embeddings.npz`. Use `--storage` para manter bases independentes. Ao trocar de extrator, recadastre as fotos em uma base compatível. Uma execução de inferência usa o conjunto cadastrado no início daquela imagem ou vídeo.
- Com a base vazia, todo gato detectado recebe `outra`. Com referências, o KNN usa os exemplos de gatos conhecidos e de `outra`. Com a métrica cosseno, a CLI marca como `outra` um gato cuja referência mais próxima fique a uma distância superior a 0,24. Esse valor é inicial e pode aceitar desconhecidos parecidos ou rejeitar gatos cadastrados em fotos difíceis. Calibre `--max-distance` com fotos separadas de gatos conhecidos e desconhecidos, usando o mesmo extrator e métrica. Outras métricas usam limiar somente se você o informar. Use `--no-distance-limit` para obter a classificação do KNN sem a rejeição por distância.
- A inferência de imagem imprime JSON em stdout com `detections`, contendo `label` e `bbox` em pixels da imagem anotada. Sem gatos, a lista fica vazia. No vídeo, use `.mp4` ou `.avi`. A saída contém os frames amostrados na resolução original, com dimensões pares exigidas pelo codificador OpenCV, e fica sem áudio. Se o FPS original for menor que o solicitado, todos os frames são processados no FPS original.

## Treino

Organize as imagens por classe, por exemplo:

```text
datasets/treino/
  gato_01/
  gato_02/
  outra/
```

```bash
python main.py train --dataset datasets/treino --crop-with-yolo --epochs 26
```

Omita `--crop-with-yolo` para imagens previamente recortadas. Cada classe precisa de mais de cinco imagens válidas e únicas. O treino separa aproximadamente 80% e 20% dentro de cada classe. A transformação aleatória é aplicada somente ao treino, com os parâmetros especificados no pedido. Em `models/` são gerados o classificador, o extrator, o manifesto de classes e imagens, gráficos de acurácia e perda e pesos por época. A exportação usa a menor perda de validação por padrão. Para selecionar a época 21 durante o treino, passe `--export-epoch 21`. Para iniciar outro treino, escolha um diretório vazio com `--output`.

## Benchmark

Prepare dois diretórios separados, ambos organizados em subpastas por classe como no treino. A referência deve conter pelo menos cinco imagens no total, incluindo gatos conhecidos e a classe `outra`. Use imagens que não participaram do treino ou da validação. No teste, use a mesma grafia para as identidades conhecidas. Identidades sem referência são avaliadas como `outra`. Separe também fotos quase duplicadas, por exemplo frames do mesmo vídeo, pois a checagem automática com SHA-256 identifica apenas arquivos com bytes idênticos.

```bash
python main.py evaluate --model-dir models --reference datasets/referencia \
  --test datasets/teste --output saidas/benchmark --crop-with-yolo
```

O benchmark recalcula os embeddings de referência e de teste em cada checkpoint. Mede K=1, 3 e 5 com as cinco métricas e produz `results.csv` e três gráficos por K. Arquivos de teste que não puderem ser lidos ou que tenham zero ou múltiplas detecções contam como erros. Com Minkowski p=2, a distância coincide com a euclidiana. Hamming compara igualdade exata entre posições dos vetores.

## Testes

A base de demonstração contém referências de Benjamin, John Lennon, Radija, Cookie e gatos desconhecidos, geradas com o extrator ImageNet.

- [Fotos de teste](tests/fotos/) contém 10 fotos da Cookie, uma da Radija e uma de um gato desconhecido. As pastas de Benjamin e John Lennon estão reservadas para fotos inéditas. [Fonte das fotos da Cookie](https://github.com/El-Chiang/CatFace/tree/master/images/cookie)
- [Resultados](resultados/) reúne as imagens já anotadas para apresentação. Para avaliar o reconhecimento, use fotos originais que ficaram fora do cadastro.

```bash
python main.py predict-image --input tests/fotos/cookie/12.jpg --output saidas/teste-cookie.png --device cpu
```

```bash
python -m pytest -q
```

Os testes da CNN executam a InceptionV3 real com inicialização local, de modo que a suíte não precisa baixar pesos.
