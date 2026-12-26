(hiCell[i0,i1,+,k,i,X,Z,h,q]) :=
!(>[l]
	(in3[l,k,i,+])
	(>[x]
		(in2[i,x,X])
		(>[z]
			(in2[i,z,Z])
			(>[u]
				(in2[l,u,X])
				(>[v]
					(in2[l,v,Z])
					!(&(carryCell[i0,i1,x,z,u,h])(andGate[i0,i1,z,v,q]))
				)
			)
		)
	)
)