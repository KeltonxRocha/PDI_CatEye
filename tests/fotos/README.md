# Fotos de teste

| Pasta | Conteúdo |
| --- | --- |
| `cookie/` | Dez fotos reservadas antes do cadastro, provenientes do [CatFace](https://github.com/El-Chiang/CatFace/tree/master/images/cookie). |
| `radija/` | Foto original da Radija reservada para teste. |
| `outra/` | Foto original do gato desconhecido na grama. |
| `resultados-anteriores/` | Cinco saídas anotadas de testes anteriores, arquivadas para consulta. |

As saídas anotadas já têm caixas e rótulos. Para avaliar a aplicação, use as fotos originais. As fotos do Benjamin com o rosto em primeiro plano e com o colar também foram cadastradas após os testes.

Exemplo de teste a partir da raiz do projeto:

```bash
python main.py predict-image --input tests/fotos/radija/radija-pose-no-chao.jpeg --output saidas/radija.png
```
