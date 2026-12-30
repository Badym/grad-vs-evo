# E8: Szczegóły

## Pytanie

Jak drobny wzór umie namalować ta sama sieć, gdy uczy ją gradient, a jak, gdy uczy ją ewolucja? I czy ewolucja gubi szczegóły dlatego, że mało za nie dostaje?

## Ustawienia

| | |
|---|---|
| Zadanie | takie jak w [e8_obraz](../e8_obraz/README.md): sieć dostaje miejsce na obrazku i ma podać kolor |
| Część 1 | szachownica 2 na 2, 4 na 4, 8 na 8 i 16 na 16 pól; każda ma 64 na 64 punkty i po połowie obu kolorów |
| Część 2 | buźka oceniana na dwa sposoby: zwykle albo tak, że oczy i uśmiech liczą się 10 razy mocniej (6% punktów, ale ok. 40% oceny) |
| Sieć | 10 wejść, dwie warstwy ukryte po 32 neurony (tanh), 3 wyjścia = 1507 wag |
| Wynik, część 1 | podobieństwo na punktach, których sieć nie widziała: 100% to obraz idealny, a 0% to jednolita plama albo coś gorszego (miara R², wyniki ujemne liczone jako 0) |
| Wynik, część 2 | wyrazistość: jak mocno oczy i uśmiech odcinają się od żółtej twarzy, 100% to tyle co w oryginale |
| Metody | gradient (Adam), algorytm genetyczny, strategia ewolucyjna |
| Strojenie | osobno dla każdego obrazu, po 5 wartości na metodę; wybór według walidacji, 3 osobne ziarna |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 10, każde z innymi brakującymi punktami i innymi wagami |

Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Co namalowała sieć](obrazy.png)

![Wyniki powtórzeń](wyniki.png)

![Przebieg uczenia](krzywe.png)

![Jak obraz powstaje](malowanie.png)

![Twarz](twarz.png)

Część 1, średnie podobieństwo na punktach, których sieć nie widziała:

| Szachownica | Gradient (Adam) | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|
| 2 na 2 | **99,9%** | 84,2% | 95,6% |
| 4 na 4 | **100,0%** | 66,0% | 91,8% |
| 8 na 8 | **99,5%** | 0,6% | 52,4% |
| 16 na 16 | **54,3%** | 0,0% | 0,0% |

Część 2, średnia wyrazistość oczu i uśmiechu:

| Ocena | Gradient (Adam) | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|
| zwykła | 98,9% | 5,3% | 49,4% |
| szczegóły ważne 10 razy | 98,2% | **32,7%** | **84,0%** |

Testy statystyczne: [statystyka.csv](statystyka.csv) (metody) i [statystyka_twarz.csv](statystyka_twarz.csv) (dwie oceny).

## Wniosek

- **Każda metoda ma swoją granicę szczegółu, ale ewolucja dochodzi do niej dużo wcześniej.** Szachownicę 8 na 8 gradient maluje prawie idealnie, strategia ewolucyjna w połowie, a algorytm genetyczny wcale. Przy 16 na 16 gradient ma jeszcze ok. 54%, a obie ewolucje 0%.
- **Gradient wygrał na każdej szachownicy, w każdym z 10 powtórzeń.** Potwierdza to też ostrożniejszy test t (p < 0,001).
- **Ewolucja gubi szczegóły między innymi dlatego, że mało za nie dostaje.** Gdy oczy i uśmiech są ważniejsze, obie ewolucje malują je wyraźniej, 10 na 10 (test t: p < 0,001). Gradientowi ta podpowiedź nie jest potrzebna.
- **To nie jest za darmo.** Strategia ewolucyjna płaci smugami na reszcie twarzy, więc ogólne podobieństwo twarzy się nie poprawiło (59% i 62%, różnica nieistotna). Algorytm genetyczny namalował tylko ciemny pierścień, a nie oczy i uśmiech.

## Na co uważać

- **Większy budżet przesuwa granicę ewolucji.** W pojedynczych próbach ze 100 000 ewaluacji strategia ewolucyjna namalowała szachownicę 8 na 8 w 96%, a 16 na 16 w 11%. Algorytm genetyczny doszedł przy 8 na 8 do 66%. Ewolucja jest więc raczej dużo wolniejsza, niż zupełnie bezradna.
- **Granica zależy też od tego, co sieć dostaje na wejściu.** Gdy w pojedynczej próbie dostała drobniejsze fale (4 zamiast 2), szachownicę 16 na 16 namalowały i gradient (100%), i strategia ewolucyjna (98%), a algorytm genetyczny nadal nie. Fale pasują akurat do pól szachownicy, więc to duża podpowiedź. Gradient bez niej umie złożyć drobny wzór z grubszych fal, a ewolucja prawie nie.
- **Szachownicę 16 na 16 da się tylko częściowo odgadnąć.** Brakuje 40% punktów, a pola mają 4 na 4 punkty. Zwykłe zgadywanie z sąsiednich punktów (interpolacja liniowa) daje kolejno 96,5%, 90,0%, 75,2% i 43,9%.
- **Miarę wyrazistości dodano po obejrzeniu pierwszych wyników,** bo samo podobieństwo nie pokazywało, że oczy i uśmiech są wyraźniejsze. Mówi ona tylko o różnicy jasności, dlatego trzeba patrzeć też na obraz.
- Strojono po jednym ustawieniu na metodę. Najlepszy krok gradientu (16 na 16) i strategii ewolucyjnej (16 na 16) jest najmniejszy ze sprawdzanych.
- Sieci w ogóle łatwiej uczą się grubych wzorów niż drobnych, także z gradientem (Rahaman i in., 2019).
- To rozszerzenie planu pracy. O tym, czy wejdzie do pracy, decyduje promotor.

## Jak powtórzyć

```
uv run python run.py e8_szczegoly
```

Trwa to ok. 16 minut (na Ryzen 5 9600X).
