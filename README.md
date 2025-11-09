# Trabalho do Filme

### 🧠 **Ideia Geral**

O sistema simula o funcionamento básico do algoritmo de recomendação da Netflix ou do IMDb.

A lógica é:

1. Cada filme é representado como um **vetor numérico** (por exemplo, suas características ou gêneros);
2. O gosto do usuário também é um **vetor** (mostrando o quanto ele gosta de cada tipo de filme);
3. O programa compara os vetores e mede o **quanto eles são parecidos** usando uma **fórmula matemática** (a distância euclidiana ou a similaridade de cosseno);
4. Os filmes com **menor distância (ou maior similaridade)** são os recomendados.

---

### 🔢 **Estrutura Matemática Usada**

- **Vetores** → representam filmes ou preferências do usuário.
- **Espaço vetorial** → o conjunto de todos os filmes, cada um ocupando uma posição nesse espaço.
- **Distância euclidiana** (ou similaridade de cosseno) → mede a semelhança entre vetores.

---

### 📐 **Fórmulas Usadas**

### 1. **Distância Euclidiana**

Essa mede “o quanto dois pontos (ou vetores) estão distantes”:

![image.png](attachment:f57e0441-7747-49d6-a747-f4b2d8650c6c:image.png)

**Interpretação:**

- Quanto **menor** o valor de `d(A, B)`, **mais parecido** o filme é com o gosto do usuário.

**Exemplo:**

Imagine que os gêneros possíveis são:

- Ação, Romance, Terror, Comédia

E o usuário gosta de:

> Ação (10), Romance (2), Terror (0), Comédia (5)
> 
> 
> → Vetor do usuário: **U = [10, 2, 0, 5]**
> 

Filme 1: “Vingadores” → [9, 1, 0, 4]

Filme 2: “Invocação do Mal” → [1, 0, 10, 0]

Agora calculamos a distância:

![image.png](attachment:bb16f8fe-a94f-4d4e-8374-7f6d0a1135e9:image.png)

✅ O “Vingadores” tem menor distância → é mais parecido → **recomendado!**

---

### 2. **Similaridade do Cosseno (alternativa mais elegante)**

Outra forma é medir o **ângulo entre os vetores**:

![image.png](attachment:d33aafe9-16f3-4759-b9c0-4dd42141bb54:image.png)

Onde:

![image.png](attachment:7abd7c95-6485-42f1-aad4-ea079d3cb09f:image.png)

O resultado vai de **-1 a 1**:

- 1 = totalmente parecido
- 0 = neutro
- 1 = oposto

---

### 💻 **Como seria o funcionamento em código (exemplo em Python)**

```python
import numpy as np

# Vetor do usuário (preferências)
usuario = np.array([10, 2, 0, 5])  # Ação, Romance, Terror, Comédia

# Filmes representados como vetores
filmes = {
    "Vingadores": np.array([9, 1, 0, 4]),
    "Invocação do Mal": np.array([1, 0, 10, 0]),
    "Gente Grande": np.array([2, 3, 0, 10])
}

def distancia_euclidiana(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

# Calcula a distância entre o usuário e cada filme
recomendacoes = {nome: distancia_euclidiana(usuario, vetor) for nome, vetor in filmes.items()}

# Ordena pelos mais próximos
recomendados = sorted(recomendacoes.items(), key=lambda x: x[1])

print("Filmes recomendados:")
for nome, distancia in recomendados:
    print(f"{nome} (distância: {distancia:.2f})")

```

📊 Saída esperada:

```
Filmes recomendados:
Vingadores (distância: 1.73)
Gente Grande (distância: 9.22)
Invocação do Mal (distância: 15.16)

```

---

### 🧩 **Resumo para o Relatório**

- **Tema:** Sistema de recomendação de filmes baseado em vetores e distância euclidiana.
- **Objetivo:** Demonstrar como conceitos de álgebra vetorial podem ser usados para medir similaridade entre objetos do mundo real.
- **Estrutura Matemática:** Vetores e funções de distância (distância euclidiana).
- **Aplicação Prática:** O código recomenda filmes com base no gosto do usuário, simulando sistemas de recomendação usados por plataformas de streaming.

Explicação da matemática (ou tentativa disso)

## 🎬 CENÁRIO

Imagine que temos **3 usuários** que avaliaram **3 filmes**:

| Filme / Usuário | Ana | Bruno | Carla |
| --- | --- | --- | --- |
| Matrix | 5 | 4 | 1 |
| Shrek | 1 | 2 | 5 |
| Avatar | 4 | 5 | 1 |

---

## 🧠 1. **Filtragem Colaborativa (Similaridade por cosseno)**

Vamos descobrir **quais filmes são parecidos**, analisando as notas dos usuários.

### Passo 1 — Transformar em vetores

Cada filme vira um vetor com as notas que recebeu:

- **Matrix** → (5, 4, 1)
- **Shrek** → (1, 2, 5)
- **Avatar** → (4, 5, 1)

---

### Passo 2 — Calcular similaridade entre filmes

![image.png](attachment:23f1b8ab-e155-40e9-823c-2b8d8d3dd814:image.png)

---

### Exemplo: Matrix × Avatar

![image.png](attachment:a811e877-026e-4c13-b3bf-993a7f05df8c:image.png)

✅ **Resultado:** 0.97 → Filmes **muito parecidos** (quem gostou de um, provavelmente gostará do outro).

---

### Exemplo: Matrix × Shrek

![image.png](attachment:ed63181d-1fa0-43bf-9f52-faad4a857b59:image.png)

✅ **Resultado:** 0.43 → Filmes **pouco parecidos** (quem gosta de Matrix, provavelmente não curte Shrek).

---

## 🧩 2. **Filtragem Baseada em Conteúdo (TF-IDF + cosseno)**

Agora, em vez de usar **notas**, usamos **descrições** dos filmes.

| Filme | Gênero | Descrição curta |
| --- | --- | --- |
| Matrix | ficção, ação | realidade simulada, luta, tecnologia |
| Shrek | animação, comédia | ogro, amizade, fantasia |
| Avatar | ficção, aventura | planeta, natureza, guerra |

---

### Passo 1 — Criar a “matriz de palavras”

Cada palavra vira uma dimensão.

Exemplo simplificado:

| Palavra | Matrix | Shrek | Avatar |
| --- | --- | --- | --- |
| tecnologia | 1 | 0 | 0 |
| luta | 1 | 0 | 0 |
| planeta | 0 | 0 | 1 |
| natureza | 0 | 0 | 1 |
| amizade | 0 | 1 | 0 |
| fantasia | 0 | 1 | 0 |

---

### Passo 2 — Calcular TF-IDF

Aqui, palavras que aparecem em **muitos filmes** valem menos,

e palavras **raras e específicas** valem mais.

Por exemplo:

- "ficção" aparece em vários → peso baixo
- "tecnologia" aparece só em Matrix → peso alto

---

### Passo 3 — Calcular novamente a **similaridade do cosseno**

O mesmo cálculo, mas agora com os vetores de palavras.

Resultado:

- Matrix × Avatar → parecido (ficção, ação, guerra, tecnologia)
- Matrix × Shrek → diferente (um é ficção, outro é comédia)

---

## 💡 Resultado final:

O sistema recomendaria assim:

- Se o usuário gostou de **Matrix**, recomenda **Avatar**.
- Se gostou de **Shrek**, recomenda filmes como **Procurando Nemo** ou **Enrolados** (baseado no conteúdo).
