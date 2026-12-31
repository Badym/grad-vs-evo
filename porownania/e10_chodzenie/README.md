# E10: Chodzący robot

## Pytanie

Czy ewolucja nauczy dwunożnego robota chodzić i ile prób potrzebuje w porównaniu z mocną wersją gradientu?

## Ustawienia

| | |
|---|---|
| Zadanie | przejść całą trasę po lekko nierównym terenie w najwyżej 32 sekundy (1600 kroków symulatora) i się nie przewrócić |
| Symulator | BipedalWalker-v3 z biblioteki Gymnasium |
| Co robot widzi | 24 liczby: pochylenie, prędkość, ułożenie nóg, czy stopy dotykają ziemi, jak daleko jest teren |
| Co robot robi | steruje 4 silnikami: w biodrach i kolanach |
| Sieć | 24 wejścia, dwie warstwy po 64 neurony, 4 wyjścia = 6020 wag |
| Punkty | za drogę do przodu (cała trasa to ok. 300), minus zużyta energia, a za upadek -100 |
| Budżet | 20 milionów kroków symulatora na każdą naukę |
| Powtórzenia | 5, każde od innej losowej sieci i na innych trasach |
| Próbny egzamin | co 500 tysięcy kroków, na 10 trasach; wybiera najlepszą sieć z całej nauki |
| Egzamin | najlepsza sieć na 50 nowych trasach |
| Umie chodzić | gdy dochodzi do końca na co najmniej 90% tras |
| Strojenie | 4 wartości jednego ustawienia na metodę, po 2 nauki, każda 10 razy krótsza niż w zawodach |

Porównywane metody:

- **Gradient (PPO):** ulepszona wersja REINFORCE z autka (Schulman i in. 2017). Druga sieć, krytyk, zgaduje, ile punktów robot jeszcze zdobędzie, i na tej podstawie ocenia ruchy.
- **Strategia ewolucyjna** i **algorytm genetyczny:** te same co w pozostałych porównaniach, po 50 sieci w pokoleniu.

**Dodatkowa zasada w nauce.** Kto przez 3 sekundy nie ruszy do przodu, kończy jak po upadku. Dotyczy wszystkich trzech metod. Bez niej strategia ewolucyjna w próbie przed zawodami nauczyła się stać w miejscu, bo za stanie nie traci się punktów, a za upadek tak. Egzaminy są według zwykłych zasad symulatora.

Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Wynik na 50 nowych trasach](wyniki.png)

![Próbne egzaminy w trakcie nauki](krzywe.png)

![Jak chodzi najlepsza sieć](chod.png)

| | Gradient (PPO) | Strategia ewolucyjna | Algorytm genetyczny |
|---|---|---|---|
| Umie chodzić (z 5 nauk) | 1 | 3 | **4** |
| Dochodzi do końca trasy (średnio) | 85% | 60% | **95%** |
| Przebyta część trasy (średnio) | 94% | 90% | **98%** |
| Kroki do pierwszego zdanego próbnego egzaminu (mediana) | **1,5 mln** | 8 mln | 11 mln |
| To samo w minutach, na jednym rdzeniu (mediana) | **5** | 16 | 22 |
| Czas całej nauki | 66 min | 37 min | 38 min |

Test statystyczny nie potwierdza żadnej różnicy w jakości chodzenia (najmniejsze p = 0,14). Przy 5 powtórzeniach trudno o pewność.

**Dogrywka.** W strojeniu gradientu dwa ustawienia wypadły prawie tak samo: krok 0,003 miał 292,7 punktu, a 0,001 miał 292,5. Wygrał większy, a w długiej nauce zaczął psuć sieć. Dlatego każda metoda dostała drugą szansę: ustawienie z drugiego miejsca w strojeniu i te same 5 powtórzeń. Opis jest w [e10_dogrywka](../e10_dogrywka/README.md), a tu najważniejsze:

| Umie chodzić (z 5 nauk) | Gradient (PPO) | Strategia ewolucyjna | Algorytm genetyczny |
|---|---|---|---|
| Ustawienie, które wygrało strojenie | 1 | **3** | **4** |
| Ustawienie z drugiego miejsca | **4** | 1 | 1 |

## Wniosek

- **Ewolucja umie nauczyć robota chodzić.** Algorytm genetyczny zrobił to w 4 naukach na 5, a jego roboty prawie się nie przewracają.
- **Gradient uczy się dużo szybciej.** Pierwszy próbny egzamin zdaje po 1,5 mln kroków, a ewolucja po 8–11 mln. Na zegarze to 5 minut zamiast 16–22.
- **Gradient potrafi zapomnieć to, co umiał.** Z krokiem 0,003 wszystkie 5 nauk zdało próbny egzamin, ale w ostatniej ćwiartce nauki co drugi próbny egzamin kończył się przed połową trasy. Ewolucji prawie się to nie zdarzało.
- **To wina ustawienia, a nie samego gradientu.** Z krokiem 0,001 gradient chodzi dobrze do końca nauki i umie chodzić 4 razy na 5.
- **Ewolucja też jest wrażliwa na ustawienia.** Z 3 razy większą wartością algorytm genetyczny spadł z 4 udanych nauk do 1, a strategia ewolucyjna z 3 do 1.
- **Metody chodzą inaczej.** Gradient zwykle chodzi szybciej (całą trasę przechodzi w 17–26 sekund, a ewolucja w 23–29), a gdy mu się nie uda, to dlatego, że upadł. Strategii ewolucyjnej, gdy jej się nie uda, zwykle brakuje czasu: idzie ostrożnie i nie zdąża przed końcem 32 sekund.

Jedno zdanie: *przy dobrze dobranym ustawieniu ewolucja uczy robota chodzić podobnie dobrze jak gradient, ale potrzebuje około 10 razy więcej kroków symulatora.*

## Na co uważać

- **Powtórzeń jest tylko 5.** Różnic w jakości nie da się tu potwierdzić, więc „podobnie dobrze” znaczy „nie widać różnicy”, a nie „na pewno tak samo”.
- **Dogrywka powstała po obejrzeniu pierwszych wyników.** Wynik główny to tabela z ustawieniami, które wygrały strojenie. Zdanie o dobrze dobranym ustawieniu bierze z każdej metody lepszą z dwóch prób, więc każdą trochę chwali.
- **Strojenie było za krótkie.** Trwało 10 razy krócej niż zawody i nie pokazało, że gradient z dużym krokiem później się psuje. To ważna lekcja: ustawienie dobre na początku nauki nie musi być dobre na dłuższą metę.
- **Wynik zależy od wybierania najlepszej sieci.** Gdyby brać ostatnią sieć zamiast najlepszej, gradient z krokiem 0,003 przechodziłby średnio tylko 33% trasy.
- **Zakres strojenia raz poszerzono**, o wartość 0,003, bo wszystkie metody wybrały wartość z brzegu. Dotyczyło to wszystkich metod.
- **PPO jest napisane od zera** i ma mniej usprawnień niż gotowe biblioteki. Dla porównania gotowa wersja ma w tym zadaniu ok. 288 punktów po 5 mln kroków ([tabela RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/benchmark.md)).
- **Czas zależy od komputera.** Liczyły się 4 nauki naraz, każda na jednym rdzeniu.
- Najtrudniejszej wersji symulatora, z dziurami i schodami, nie sprawdzano, bo nawet gotowe biblioteki słabo sobie z nią radzą.
- To rozszerzenie planu pracy. O tym, czy wejdzie do pracy, decyduje promotor.

## Jak powtórzyć

```
uv run python run.py e10_chodzenie
```

Trwa to kilka godzin na 4 rdzeniach. Naukę można przerwać (Ctrl+C) i wznowić tą samą komendą. Program pilnuje, żeby komputer w tym czasie nie zasnął. Animację chodzenia widać na stronie, w zakładce „Robot”.
