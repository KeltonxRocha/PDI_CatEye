# Fotos de teste

| Pasta | Conteúdo |
| --- | --- |
| [Benjamin](benjamin/) | Aguardando uma foto original para avaliação. |
| [Cookie](cookie/) | Dez fotos reservadas antes do cadastro, provenientes do [CatFace](https://github.com/El-Chiang/CatFace/tree/master/images/cookie). |
| [John Lennon](john-lennon/) | Aguardando uma foto original para avaliação. |
| [Radija](radija/) | Uma foto original reservada para teste. |
| [Outra](outra/) | Foto original do gato desconhecido na grama. |

Use fotos originais que ficaram fora do cadastro para avaliar o reconhecimento. As imagens com caixas e rótulos ficam na [galeria de resultados](../../resultados/README.md).

Exemplo de teste a partir da raiz do projeto:

```bash
python main.py predict-image --input tests/fotos/radija/radija-pose-no-chao.jpeg --output saidas/radija.png
```
