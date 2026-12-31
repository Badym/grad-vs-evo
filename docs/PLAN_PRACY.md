# Plan pracy magisterskiej

**Temat:** Analiza porównawcza metod uczenia sieci neuronowych: gradient a ewolucja
**Promotor:** ________
**Termin oddania pracy:** ________ (do ustalenia z promotorem)

---

## 1. O co chodzi w pracy

Porównuję dwa sposoby uczenia tych samych sieci neuronowych:

- **gradient** – propagacja wsteczna (SGD, Adam),
- **ewolucja** – neuroewolucja (algorytm genetyczny, strategia ewolucyjna, NEAT).

Sprawdzam, czy ewolucja może zastąpić gradient i w jakich sytuacjach któraś metoda ma wyraźną przewagę.

**Pytanie badawcze:** Czy metody ewolucyjne mogą być alternatywą dla propagacji wstecznej, a jeśli tak – w jakich warunkach?

**Hipotezy robocze** (do potwierdzenia albo obalenia):

| Nr | Hipoteza | Sprawdzana w |
|----|----------|--------------|
| H1 | Przy dużych sieciach i uczeniu nadzorowanym gradient wygrywa jakością i czasem. | E3, E4 |
| H2 | Przy małych sieciach ewolucja osiąga podobną jakość. | E2 |
| H3 | Gdy gradientu nie da się policzyć (sieć nieróżniczkowalna), ewolucja jest lepsza. | E5 |
| H4 | NEAT znajduje mniejsze sieci niż ręcznie dobrana architektura. | E1, E2 |
| H5 | Przewaga gradientu rośnie razem z liczbą wag sieci. | E3 |

---

## 2. Rozmowa z promotorem – co ustalić

Na spotkanie warto przynieść ten plan. Łatwiej rozmawiać o konkretach niż o samym temacie.

- [ ] Termin oddania pracy i terminy pośrednie (np. kiedy pierwszy rozdział do wglądu)
- [ ] Czy mogę używać gotowych bibliotek (PyTorch, neat-python), czy algorytmy piszę sam?
- [ ] Czy ewolucja struktury sieci (NEAT) ma wejść do pracy? Prototyp jest gotowy, napisany od zera
- [ ] Czy wchodzi uczenie ze wzmocnieniem (autko na torze, prototyp gotowy), czy tylko klasyczne zbiory danych?
- [ ] Czy zakres z punktu 4 (wersja minimalna + rozszerzenia) jest w porządku?
- [ ] Oczekiwana objętość pracy, szablon wydziałowy, LaTeX czy Word, styl bibliografii
- [ ] Jak często się spotykamy i w jakiej formie raportuję postępy
- [ ] Czy uczelnia daje dostęp do mocy obliczeniowej (np. PLGrid), gdyby była potrzebna
- [ ] Formularz tematu: informacje niejawne – **NIE**

---

## 3. Etapy i harmonogram

| Etap | Co robię | Ile czasu | Efekt |
|------|----------|-----------|-------|
| 0. Start | spotkanie z promotorem, ustalenie zakresu | 1–2 tyg. | zatwierdzony zakres |
| 1. Literatura | czytanie, notatki, bibliografia | 3–4 tyg. | lista źródeł, szkic rozdziałów 2–4 |
| 2. Środowisko | wspólna sieć, gradient, GA, ES, NEAT, zapis wyników | 5–8 tyg. | działający kod sprawdzony na XOR |
| 3. Eksperymenty | uruchamianie eksperymentów E1–E5 (+ rozszerzenia) | 3–4 tyg. | wyniki w CSV |
| 4. Analiza | statystyka, wykresy, wnioski | 2 tyg. | rozdział z wynikami |
| 5. Pisanie | pozostałe rozdziały, poprawki od promotora | 4–6 tyg. | pełna wersja pracy |
| 6. Finał | formatowanie, antyplagiat (JSA), oddanie | 1–2 tyg. | praca złożona |

Etapy częściowo na siebie zachodzą: rozdziały teoretyczne piszę w trakcie programowania, a eksperymenty liczą się w tle, gdy piszę.

### Przykładowy kalendarz (jeśli oddanie ok. czerwca 2027)

| Miesiąc | Plan |
|---------|------|
| grudzień 2026 | promotor, zakres, start literatury, instalacja Pythona i PyTorcha |
| styczeń 2027 | literatura, pierwszy prototyp (XOR, Iris), szkic rozdziałów 2–3 |
| luty 2027 | sesja – mniej czasu; algorytm genetyczny, strategia ewolucyjna, zapis wyników |
| marzec 2027 | NEAT, eksperymenty E1–E3, szkic rozdziału 4 |
| kwiecień 2027 | eksperymenty E4–E5 (+ rozszerzenia), analiza wyników |
| maj 2027 | rozdziały: środowisko, metodyka, wyniki, dyskusja, wstęp; wersja do promotora |
| czerwiec 2027 | poprawki, antyplagiat, oddanie |

Po rozmowie z promotorem przesunąć daty pod prawdziwy termin. Zostawić **2–3 tygodnie zapasu** na końcu.

---

## 4. Zakres badań

### Metody

- **Gradient:** SGD, Adam
- **Ewolucja wag:** algorytm genetyczny (GA), strategia ewolucyjna (OpenAI-ES lub CMA-ES)
- **Ewolucja struktury:** NEAT

### Wersja minimalna – to musi być

| Nr | Zadanie | Co sprawdzam |
|----|---------|--------------|
| E1 | XOR, dwa księżyce, parzystość N bitów | czy wszystko działa; jaką sieć znajdzie NEAT |
| E2 | Iris, Wine, Breast Cancer | jakość i czas na małych sieciach |
| E3 | to samo zadanie, coraz więcej wag | kiedy ewolucja przestaje dawać radę (**najważniejszy eksperyment**) |
| E4 | bazgroły z Quick, Draw! (w razie potrzeby też MNIST) | granice możliwości neuroewolucji |
| E5 | sieć z funkcją skokową / wagami binarnymi | co, gdy gradientu nie da się policzyć |

### Rozszerzenia – jeśli starczy czasu

| Nr | Zadanie | Co sprawdzam |
|----|---------|--------------|
| E6 | sterowanie: autko na torze (prototyp gotowy), w razie potrzeby CartPole | ewolucja kontra gradientowe uczenie ze wzmocnieniem (REINFORCE) |
| E7 | liczenie na wielu rdzeniach (prototyp gotowy) | o ile szybciej liczy ewolucja przy zrównolegleniu |
| E8 | malowanie obrazu z pamięci (prototyp gotowy) | czy ewolucja umie dopracować szczegóły, gdy odpowiedzi jest bardzo dużo |
| E9 | labirynt ze ślepym zaułkiem przy mecie (prototyp gotowy) | co, gdy punkty prowadzą w pułapkę; czy pomaga nagroda za nowość |
| E10 | dwunożny robot uczy się chodzić (prototyp gotowy) | ewolucja kontra mocna wersja gradientu (PPO) na długim i trudnym zadaniu |

**Zasada:** najpierw porządnie E1–E5, dopiero potem rozszerzenia.

---

## 5. Zasady uczciwego porównania

- Ta sama sieć, ten sam sposób losowania wag początkowych, ten sam podział danych.
- Ten sam budżet: liczę przejścia sieci w przód (ewaluacje) w obu metodach; dodatkowo mierzę czas.
- Tyle samo prób strojenia ustawień (hiperparametrów) dla każdej metody.
- Czas obu metod mierzony na tym samym sprzęcie.
- Każdy eksperyment powtórzony 10–30 razy z różnymi ziarnami losowości.
- Wyniki: mediana i rozrzut, wykresy pudełkowe, test Manna-Whitneya lub Wilcoxona, test Friedmana przy wielu zbiorach.

### Wspólny schemat E1–E5

Ustalony przed ostatecznym liczeniem, żeby wszystkie porównania dało się zestawić ze sobą.

| Co | Zasada |
|----|--------|
| **Metody** | E1–E4: SGD, Adam, algorytm genetyczny, strategia ewolucyjna. E5: zamiast SGD jest gradient zastępczy, bo tam pytanie dotyczy zablokowanego gradientu |
| **SGD** | na wszystkich danych do nauki naraz, bez paczek i bez pędu, tak samo jak Adam. Dzięki temu jedna ewaluacja znaczy to samo w każdej metodzie |
| **Strojenie** | każda metoda dostaje 5 wartości jednego ustawienia, każda sprawdzona na 3 osobnych ziarnach (100–102). Wygrywa najmniejszy średni błąd na walidacji |
| **Budżet** | w jednym porównaniu taki sam dla każdej metody (5000 albo 10 000 ewaluacji) |
| **Powtórzenia** | 20 w E1 i małym E5, 30 w E2, 10 w E3, E4 i dużym E5 |
| **Dane** | trzy części: nauka, walidacja, test. Do testu idzie sieć z najlepszego próbnego egzaminu |
| **Wyjątek** | XOR i parzystość: przykładów jest tak mało, że sieć widzi wszystkie. Nie ma walidacji ani testu, więc o ustawieniach decyduje błąd na tych samych przykładach. To sprawdzenie, czy metody działają, a nie dowód |
| **Testy w jednym porównaniu** | Wilcoxona i ostrożniejszy test t (Nadeau, Bengio 2003), oba z poprawką Holma na liczbę par metod. Dwa księżyce mają w każdym powtórzeniu nowe punkty, więc wystarcza tam test Wilcoxona |
| **NEAT** | osobne porównanie na zadaniach z E1 i E2, w tych samych warunkach. Sam buduje sieć, więc nie da się go wstawić do porównań, w których sieć jest wspólna |
| **Test na wielu zbiorach naraz** | Friedmana, a po nim Nemenyiego (Demšar 2006). Sześć zbiorów: dwa księżyce, Iris, Wine, Breast Cancer, odręczne cyfry i bazgroły. Dla cyfr bierzemy środkową wielkość sieci z E3, czyli 32 neurony |

**Co mierzę:** jakość na zbiorze testowym, tempo uczenia (względem ewaluacji i czasu), rozrzut wyników, zużycie pamięci, wrażliwość na ustawienia, rozmiar sieci (NEAT).

---

## 6. Narzędzia i sprzęt

- **Język i biblioteki:** Python 3.12, PyTorch, NumPy, pandas, scikit-learn, SciPy, matplotlib, Gymnasium (tylko jeśli dojdzie CartPole)
- **Mój komputer:** Ryzen 5 9600X, 32 GB RAM, Radeon RX 9060 XT – zaczynam na samym procesorze, kartę dokładam przy E3/E4
- **Plan B:** laptop z RTX 4060 – zawsze cały eksperyment na jednym komputerze
- **Organizacja:** kod w repozytorium na GitHubie, ustawienia eksperymentów w plikach YAML, wyniki w CSV z zapisanym sprzętem i wersjami bibliotek
- **Bibliografia:** Zotero
- **Pisanie:** LaTeX (Overleaf) lub Word – według wymagań wydziału

---

## 7. Układ pracy

1. Wstęp – cel, pytanie badawcze, zakres
2. Sztuczne sieci neuronowe – podstawy
3. Uczenie gradientowe – propagacja wsteczna, SGD, Adam, ograniczenia
4. Algorytmy ewolucyjne i neuroewolucja – GA, ES, CMA-ES, NEAT, przegląd prac
5. Środowisko badawcze – budowa i implementacja
6. Metodyka badań – zbiory, metryki, budżet, statystyka
7. Wyniki eksperymentów
8. Dyskusja – w czym która metoda ma przewagę
9. Podsumowanie i dalsze kierunki

Bibliografia, załączniki.

---

## 8. Literatura na start

- Rumelhart, Hinton, Williams (1986) – propagacja wsteczna
- Montana, Davis (1989) – jedno z pierwszych porównań GA z propagacją wsteczną
- Williams (1992) – REINFORCE, gradient bez klucza odpowiedzi
- Schulman i in. (2017) – PPO, mocniejsza wersja gradientu bez klucza odpowiedzi
- Yao (1999), *Evolving Artificial Neural Networks* – przegląd neuroewolucji
- Hansen, Ostermeier (2001) – CMA-ES
- Woolley, Stanley (2011) – dlaczego ewolucji trudno odtworzyć zadany obraz
- Rahaman i in. (2019) – dlaczego sieci łatwiej uczą się grubych wzorów niż drobnych
- Secretan i in. (2011) – Picbreeder, czyli ewolucja obrazów, które ocenia człowiek
- Tancik i in. (2020) – jak sieć uczy się obrazu z położenia punktów
- Stanley, Miikkulainen (2002) – NEAT
- Lehman, Stanley (2011) – szukanie nowości zamiast celu (*novelty search*)
- Nadeau, Bengio (2003) – test t z poprawką na wspólne dane
- Bellemare i in. (2016) – premia za rzadko odwiedzane miejsca w uczeniu ze wzmocnieniem
- Demšar (2006) – statystyczne porównywanie algorytmów na wielu zbiorach
- Salimans i in. (2017) – strategie ewolucyjne jako alternatywa w uczeniu ze wzmocnieniem
- Such i in. (2017), *Deep Neuroevolution* – GA uczy sieci z milionami wag
- Stanley, Clune, Lehman, Miikkulainen (2019) – przegląd w *Nature Machine Intelligence*

Na początek najlepiej przeczytać **Yao (1999)** i **Stanley i in. (2019)** – dają obraz całego tematu.

---

## 9. Ryzyka

| Ryzyko | Co robię |
|--------|----------|
| Za szeroki zakres | trzymam się wersji minimalnej; rozszerzenia dopiero po E1–E5 |
| NEAT słabo radzi sobie z trudniejszymi zadaniami | opisuję to jako wynik; do porównania można wziąć gotową bibliotekę neat-python (jeśli promotor pozwoli) |
| Eksperymenty liczą się za długo | mniejsze sieci lub część MNIST, liczenie w nocy, karta graficzna, laptop z RTX |
| Problemy z kartą AMD na Windowsie | liczę na procesorze albo na RTX 4060 |
| Zarzut nieuczciwego porównania | równy budżet ewaluacji i strojenia, dokładnie opisany w metodyce |
| Ewolucja wszędzie przegrywa | to też jest wynik – opisuję dlaczego; E5 pokazuje, gdzie ewolucja ma sens |
| Brak czasu pod koniec | zapas w harmonogramie; rozdziały teoretyczne piszę wcześnie |

---

## 10. Najbliższe kroki

- [ ] Umówić spotkanie z promotorem i przejść przez punkt 2
- [ ] Wypełnić formularz tematu (informacje niejawne: NIE)
- [ ] Przeczytać Yao (1999) i Stanley i in. (2019)
- [x] Zainstalować Pythona 3.12 i PyTorcha (wersja na procesor)
- [x] Założyć repozytorium i zrobić pierwszy prototyp: XOR uczony gradientem i prostym algorytmem genetycznym
- [ ] Założyć bibliotekę w Zotero
