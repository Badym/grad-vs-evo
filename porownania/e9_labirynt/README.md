# E9: Labirynt

## Pytanie

Co się dzieje, gdy punkty prowadzą w pułapkę? Czy ewolucja wyjdzie z niej łatwiej niż gradient i czy pomoże nagroda za nowość zamiast za wynik?

## Ustawienia

| | |
|---|---|
| Zadanie | dojść od startu do mety w labiryncie 8 na 8 pól, w najwyżej 150 krokach |
| Co robot widzi | odległość do ściany w 5 kierunkach i kompas: gdzie jest meta w linii prostej, przez ściany |
| Co robot robi | w każdym kroku wybiera skręt i prędkość |
| Sieć | 7 wejść, 8 neuronów ukrytych, 2 wyjścia = 82 wagi |
| Punkty | za to, o ile bliżej mety (w linii prostej) robot skończył |
| Labirynty | losowe, 20 bez pułapki i 20 z pułapką, w każdym powtórzeniu inny |
| Wynik | w ilu labiryntach robot doszedł do mety |
| Budżet | 5000 ewaluacji na metodę (jedna ewaluacja to jeden spacer), nauka kończy się na mecie |
| Strojenie | 5 wartości jednego ustawienia na metodę, na 3 innych labiryntach, osobno dla każdego rodzaju |

W obu rodzajach labiryntu droga do mety ma 12 pól. Różnią się tylko tym, dokąd prowadzą punkty:

- **Bez pułapki:** każdy krok właściwej drogi zbliża do mety.
- **Z pułapką:** kto idzie zawsze tam, skąd jest bliżej, kończy w ślepym zaułku. Żeby dojść, trzeba się po drodze oddalić o co najmniej 1,5 pola, czyli stracić punkty.

Porównywane metody:

- **Gonią za metą:** gradient (REINFORCE), algorytm genetyczny i strategia ewolucyjna. Dostają punkty za bliskość mety.
- **Szukają nowości:** ta sama ewolucja i ten sam gradient, ale punkty są za co innego. Ewolucja dostaje je za to, że robot skończył daleko od miejsc, w których roboty już kończyły (Lehman, Stanley 2011). Gradient dostaje je za wchodzenie w rzadko odwiedzane miejsca (podobnie jak u Bellemare'a i in. 2016). O mecie obie metody nic nie wiedzą, tylko zapamiętują najlepszą dotąd sieć.
- **Losowanie:** punkt odniesienia bez uczenia.

Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![W ilu labiryntach robot doszedł do mety](wyniki.png)

![Gdzie kończyły roboty](trasy.png)

![Wynik w trakcie uczenia](krzywe.png)

W ilu labiryntach z 20 robot doszedł do mety, a w nawiasie po ilu ewaluacjach (mediana):

| Metoda | Bez pułapki | Z pułapką |
|---|---|---|
| Gradient (REINFORCE) | 18 (900) | **0** |
| Algorytm genetyczny | 20 (600) | 5 |
| Strategia ewolucyjna | 14 (4000) | **0** |
| Gradient za nowość | 18 (1325) | **15** (1850) |
| Ewolucja za nowość | 20 (750) | **17** (2650) |
| Losowanie | 14 (2225) | 2 |

Czas całego budżetu: ok. 22–35 s gradient, ok. 5–9 s algorytm genetyczny i losowanie, ok. 9–12 s strategia ewolucyjna.

**Dwa dodatkowe sprawdzenia.** Pierwsze: u gradientu liczy się tylko spacer samej sieci. W nauce chodzą jednak roboty z losowo zmienianymi ruchami i niektóre dochodziły do mety, zanim zrobiła to sama sieć. Gdy policzyć także je, w labiryntach z pułapką:

| | Sama sieć | Sama sieć albo robot z losowymi zmianami |
|---|---|---|
| Gradient za nowość | 15 z 20 | 17 z 20 |
| Gradient (REINFORCE) | 0 z 20 | 0 z 20 |
| Gradient, 2 albo 4 razy większe losowe zmiany | 0 z 20 | 4 z 20 |

Drugie: w strojeniu na labiryntach z pułapką algorytm genetyczny i strategia ewolucyjna utknęły przy każdej wartości, więc wybór był prawie przypadkowy. Dlatego sprawdzono też inne wartości na tych samych 20 labiryntach:

| Siła mutacji | 0,03 | 0,1 (wybrana) | 0,3 | 1 | 3 |
|---|---|---|---|---|---|
| Algorytm genetyczny: ile labiryntów z 20 | 3 | 5 | 7 | 6 | 9 |

Strategia ewolucyjna z większym krokiem (0,1 i 0,3) przeszła 1 i 0 labiryntów.

## Wniosek

- **Bez pułapki radzą sobie wszyscy.** Algorytm genetyczny i ewolucja za nowość doszły do mety 20 na 20, gradient 18 na 20. Testy nie potwierdzają różnic między metodami.
- **Pułapka zatrzymuje tych, którzy gonią za metą.** Ta sama długość drogi, a gradient spadł z 18 do 0, algorytm genetyczny z 20 do 5, a strategia ewolucyjna z 14 do 0. Roboty tłoczą się w zaułku, bo każdy krok z powrotem wygląda na gorszy.
- **Pomogła nagroda za nowość, a nie sama ewolucja.** Z nią ewolucja przeszła 17 labiryntów zamiast 5 (p = 0,009), a gradient 15 zamiast 0 (p = 0,006).
- **Ewolucja za nowość i gradient za nowość wypadły podobnie:** 17 i 15 (p = 0,72), a licząc roboty z losowymi zmianami po 17. Przewagi ewolucji tu nie widać.
- **Zwykły algorytm genetyczny radzi sobie trochę lepiej niż zwykły gradient**, 5 do 0, ale test tego nie potwierdza (p = 0,14). Nie jest też wyraźnie lepszy od losowania (p = 0,72). Z najsilniejszą mutacją przeszedłby 9 labiryntów, czyli nadal dużo mniej niż z nagrodą za nowość.
- **To nie samo szczęście.** Losowanie przeszło 2 labirynty z pułapką, a ewolucja za nowość 17 (p = 0,004). W autku (E6) losowanie prawie dorównywało ewolucji, tutaj już nie.

Jedno zdanie: *gdy punkty prowadzą w ślepy zaułek, ważniejsze od wyboru między gradientem a ewolucją jest to, za co daje się punkty.*

## Na co uważać

- **Sieć uczy się jednej drogi, a nie chodzenia po labiryntach.** Gdy robot rusza z miejsca przesuniętego o najwyżej 0,2 pola i lekko obrócony, sieci z ewolucji za nowość dochodzą do mety w pułapce tylko w 25% prób, a z gradientu za nowość w 20%.
- **Strojenie w pułapce nie zawsze miało z czego wybierać.** Zwykły gradient, algorytm genetyczny i strategia ewolucyjna utknęły na labiryntach do strojenia przy każdej wartości. Dlatego 5 labiryntów algorytmu genetycznego to wynik niepewny: zależnie od ustawienia wychodzi od 3 do 9.
- **Nowość pomaga, bo labirynt jest mały i zamknięty.** W świecie, w którym nowych miejsc jest bez końca, samo szukanie nowości mogłoby prowadzić donikąd.
- **Nagroda za nowość nie jest w obu metodach taka sama.** Ewolucja patrzy tylko na to, gdzie robot skończył, a gradient na całą drogę, bo potrzebuje punktów za ruchy.
- Labirynty z pułapką były tak losowane, żeby pułapka na pewno była. Wynik nie mówi, jak często takie pułapki zdarzają się w prawdziwych zadaniach.
- Strategia ewolucyjna i REINFORCE to najprostsze metody w swoich rodzinach. Strategii ewolucyjnej w wersji za nowość tu nie sprawdzono.
- Oba dodatkowe sprawdzenia powstały po obejrzeniu wyników i nie są częścią `run.py`.
- Wartości p dotyczą przebytej części drogi do mety (test Wilcoxona z poprawką Holma na 15 par metod), nie samej liczby dojść. Wszystkie pary: [statystyka.csv](statystyka.csv).
- To rozszerzenie planu pracy. O tym, czy wejdzie do pracy, decyduje promotor.

## Jak powtórzyć

```
uv run python run.py e9_labirynt
```

Trwa to około pół godziny.
