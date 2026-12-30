# E8: Obraz z pamięci

## Pytanie

Jak dokładnie umie malować ta sama sieć, gdy uczy ją gradient, a jak, gdy uczy ją ewolucja? Czy zależy to od obrazu?

## Ustawienia

| | |
|---|---|
| Zadanie | sieć dostaje miejsce na obrazku i ma podać kolor, który tam jest |
| Obrazy | rysunek buźki i dwa zdjęcia (kwiat, pagoda), każdy 64 na 64 punkty |
| Podział | 60% punktów do nauki, 20% do walidacji, 20% do testu; sieć musi zgadnąć punkty, których nie widziała |
| Sieć | 10 wejść, dwie warstwy ukryte po 32 neurony (tanh), 3 wyjścia (czerwony, zielony, niebieski) = 1507 wag |
| Wejścia | położenie punktu: 2 liczby oraz ich sinusy i cosinusy, które pomagają w szczegółach |
| Wynik | podobieństwo na punktach testowych: 100% to obraz idealny, a 0% to jednolita plama w średnim kolorze (miara R², wyniki ujemne liczone jako 0) |
| Gradient | Adam |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Strategia ewolucyjna | jedna sieć i 50 jej zmienionych kopii (szum 0,05) |
| Strojenie | osobno dla każdego obrazu, po 5 wartości na metodę; wybór według walidacji, 3 osobne ziarna |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 10, każde z innymi brakującymi punktami i innymi wagami |

Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Co namalowała sieć](obrazy.png)

![Jak obraz powstaje](malowanie.png)

![Wyniki powtórzeń](wyniki.png)

![Przebieg uczenia](krzywe.png)

Średnie podobieństwo na punktach, których sieć nie widziała:

| Obraz | Gradient (Adam) | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|
| Buźka | **99,8%** | 71,2% | 88,2% |
| Kwiat | **94,4%** | 75,8% | 88,5% |
| Pagoda | **95,9%** | 87,3% | 90,3% |

| | Gradient (Adam) | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|
| Ewaluacje do 80%: buźka, kwiat, pagoda (mediana) | do 50, do 50, 200 | nie osiągnięto, nie osiągnięto, 4175 | 5400, 3425, 1775 |
| Czas całego budżetu | ok. 12 s | ok. 5,5 s | ok. 5,5 s |

Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **Gradient wygrał na każdym obrazie, w każdym z 10 powtórzeń.** Różnice potwierdza też ostrożniejszy test t (p < 0,001).
- **Największa różnica jest w szybkości.** Na buźce i kwiecie gradient po 50 próbach maluje mniej więcej tak dobrze jak strategia ewolucyjna po 10 000.
- **Ewolucja najpierw łapie duże plamy, a szczegóły prawie wcale.** Algorytm genetyczny namalował żółte koło na niebieskim tle, ale bez oczu i uśmiechu. Gradient dostaje podpowiedź dla każdej wagi, a ewolucja tylko jedną liczbę na cały obraz, w której mały szczegół prawie nie jest widoczny. Sprawdza to osobne porównanie: [e8_szczegoly](../e8_szczegoly/README.md).
- **Obraz prosty dla człowieka okazał się dla ewolucji najtrudniejszy.** Na buźce jej strata do gradientu jest największa (12 i 29 punktów procentowych), a na pagodzie dużo mniejsza (6 i 9).
- **Rodzaj ewolucji znów ma znaczenie.** Strategia ewolucyjna była lepsza od algorytmu genetycznego 10 na 10 na każdym obrazie, tak jak w [e4_bazgroly](../e4_bazgroly/README.md).
- **Gradient się przeucza, ewolucja nie.** Na kwiecie po 1000 prób gradient ma na nowych punktach ok. 94%, a po 10 000 ok. 92%, choć obraz wydaje się ostrzejszy.

## Na co uważać

- **Większy budżet zmniejsza różnicę, ale jej nie usuwa.** W jednej próbie ze 100 000 ewaluacji strategia ewolucyjna doszła do 97% (buźka), 92% (kwiat) i 92% (pagoda), czyli nadal mniej niż gradient po 10 000.
- **Sieć nie jest tu najlepszym sposobem na wypełnianie dziur.** Zwykłe zgadywanie z sąsiednich punktów (interpolacja liniowa) daje 95,9%, 94,2% i 95,4%. Gradient jest wyraźnie lepszy tylko na buźce, a obie ewolucje są gorsze na każdym obrazie. Zadanie służy do porównania metod uczenia, a nie do naprawiania zdjęć.
- **Wysoki procent nie znaczy, że obraz jest ostry.** Pagoda algorytmu genetycznego ma 87%, bo zgadzają się duże jasne i ciemne plamy.
- Trzy obrazy to mało. Nie wiadomo, czy wnioski są takie same dla innych.
- Na pagodzie najlepszy krok gradientu (0,001) jest najmniejszy ze sprawdzanych, więc wynik gradientu może być trochę zaniżony.
- Strojono po jednym ustawieniu na metodę. Liczbę fal na wejściu (2) wybrano po krótkiej próbie, w której algorytm genetyczny wypadał lepiej z 2 falami niż z 4.
- To, że ewolucji trudno odtworzyć z góry zadany obraz, opisali już Woolley i Stanley (2011), dla sieci NEAT.
- To rozszerzenie planu pracy. O tym, czy wejdzie do pracy, decyduje promotor.

## Skąd są zdjęcia

Oba są w bibliotece scikit-learn: `flower.jpg` ([vultilion](https://www.flickr.com/photos/vultilion/6056698931/), Flickr) i `china.jpg` ([danielbuechele](https://www.flickr.com/photos/danielbuechele/6061409035/), Flickr), licencja [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Zostały przycięte do kwadratu i zmniejszone. Buźkę rysuje program.

## Jak powtórzyć

```
uv run python run.py e8_obraz
```

Trwa to ok. 11 minut (na Ryzen 5 9600X).
