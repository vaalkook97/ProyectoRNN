f = open('train.py', encoding='utf-8').read()
if '__name__' not in f:
    f += '\n\nif __name__ == "__main__":\n    main()\n'
    open('train.py', 'w', encoding='utf-8').write(f)
    print('Listo - se agregó el bloque main')
else:
    print('El bloque main ya existe')
