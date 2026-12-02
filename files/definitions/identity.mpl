(identity[X,id]) :=
(&
	(>[x,y]
		(in2[x,y,id])
		(&(in[x,X])(=[x,y]))
	)
	(>[x,y]
		(&(in[x,X])(=[x,y]))
		(in2[x,y,id])
	)
)